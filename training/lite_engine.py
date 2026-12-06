"""FeatherTalk LiteRT engine: pure-int8, CPU-only, no PyTorch.

    python lite_engine.py render  --bundle . --audio speech.wav --out talk.mp4
    python lite_engine.py features --bundle . --audio speech.wav --out feats.npy

    from lite_engine import FeatherTalkLite
    eng = FeatherTalkLite("feathertalk_bundle")
    eng.render("speech.wav", "talk.mp4")

Needs: ai-edge-litert, numpy, opencv-python-headless, and the ffmpeg binary.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_core as C  # noqa: E402  (torch-free at import time)

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # older wheels
    from tflite_runtime.interpreter import Interpreter  # type: ignore


class LiteRunner:
    """One .tflite signature with int8 quantize/dequantize handled for you."""

    def __init__(self, path: str, threads: int | None = None):
        self.interp = Interpreter(model_path=path, num_threads=threads or os.cpu_count() or 1)
        self.run = self.interp.get_signature_runner()
        self.inputs = self.run.get_input_details()
        self.outputs = self.run.get_output_details()
        self.in_names = list(self.inputs)
        self.out_name = list(self.outputs)[0]

    def qparams(self, name):
        d = self.inputs[name]
        return d["dtype"], d["quantization"]

    def quantize(self, name, x: np.ndarray) -> np.ndarray:
        dtype, (scale, zp) = self.qparams(name)
        if dtype == np.float32:
            return x.astype(np.float32)
        info = np.iinfo(dtype)
        return np.clip(np.round(x / scale + zp), info.min, info.max).astype(dtype)

    def dequantize(self, y: np.ndarray) -> np.ndarray:
        d = self.outputs[self.out_name]
        if d["dtype"] == np.float32:
            return y
        scale, zp = d["quantization"]
        return (y.astype(np.float32) - zp) * scale

    def __call__(self, *quantized_inputs) -> np.ndarray:
        return self.run(**dict(zip(self.in_names, quantized_inputs)))[self.out_name]


class PingPong:
    """Same resource-frame walk as FeatherTalk's inference.py (forward, then backward, ...)."""

    def __init__(self, n, start=0):
        self.n, self.index, self.step = n, start, 0

    def next(self):
        if self.index >= self.n - 1:
            self.step = -1
        if self.index <= 0:
            self.step = 1
        self.index += self.step
        return self.index


class FeatherTalkLite:
    def __init__(self, bundle_dir: str, threads: int | None = None, load_visual: bool = True):
        self.dir = bundle_dir
        with open(os.path.join(bundle_dir, "config.json")) as f:
            self.cfg = json.load(f)
        self.threads = threads or os.cpu_count() or 1
        self.audio = LiteRunner(os.path.join(bundle_dir, self.cfg["audio_model"]), self.threads)
        self.visual = None
        if load_visual:
            self.visual = LiteRunner(os.path.join(bundle_dir, self.cfg["visual_model"]), self.threads)
            self._load_resources()

    # ------------------------------------------------------------------ audio
    def features(self, wav: np.ndarray) -> np.ndarray:
        """16 kHz mono float waveform -> [frames, 2, 768] (int8 DistilHuBERT, dequantized)."""
        windows, total = C.make_windows(wav)
        name = self.audio.in_names[0]
        outs = [self.audio.dequantize(self.audio(self.audio.quantize(name, w[None])))[0] for w in windows]
        return C.stitch_windows(np.stack(outs), total)

    # ------------------------------------------------------------------ visual
    def _load_resources(self):
        meta = np.load(os.path.join(self.dir, "frames", "meta.npz"))
        self.bboxes = meta["bboxes"].astype(int)
        self.n_frames = len(self.bboxes)
        self.frame_paths = [os.path.join(self.dir, "frames", f"{i}.jpg") for i in range(self.n_frames)]
        y1, y2, x1, x2 = self.cfg["mouth_fill_rect"]
        img_name, aud_name = self.visual.in_names        # args_0 = image, args_1 = audio
        self.img_name, self.aud_name = img_name, aud_name
        # uint8 pixel -> int8 model input, as a 256-entry lookup table
        self.pix_lut = self.visual.quantize(img_name, np.arange(256, dtype=np.float32) / 255.0)
        dtype, (scale, zp) = self.visual.qparams(aud_name)
        self.aud_zero = self.visual.quantize(aud_name, np.zeros(1, np.float32))[0]
        out = self.visual.outputs[self.visual.out_name]
        # int8 model output -> uint8 pixel, as a lookup table too
        if out["dtype"] != np.float32:
            info = np.iinfo(out["dtype"])
            codes = np.arange(info.min, info.max + 1)
            self.out_lut = np.clip(self.visual.dequantize(codes.astype(out["dtype"])) * 255.0, 0, 255).astype(np.uint8)
            self.out_off = -int(info.min)
        else:
            self.out_lut = None
        # model inputs per resource frame (reference + mouth-masked), precomputed once
        self.inputs_q = np.empty((self.n_frames, 6, C.IMAGE, C.IMAGE), dtype=self.pix_lut.dtype)
        self.sizes = []
        for i, p in enumerate(self.frame_paths):
            img = cv2.imread(p)
            crop, size = self._crop(img, self.bboxes[i])
            inner = crop[4:4 + C.IMAGE, 4:4 + C.IMAGE]
            masked = inner.copy()
            masked[y1:y2, x1:x2] = 0
            self.inputs_q[i, :3] = self.pix_lut[inner.transpose(2, 0, 1)]
            self.inputs_q[i, 3:] = self.pix_lut[masked.transpose(2, 0, 1)]
            self.sizes.append(size)
        first = cv2.imread(self.frame_paths[0])
        self.height, self.width = first.shape[:2]

    @staticmethod
    def _crop(img, bbox):
        xmin, ymin, xmax, ymax = bbox
        region = img[ymin:ymax, xmin:xmax]
        h, w = region.shape[:2]
        return cv2.resize(region, (C.CROP, C.CROP), interpolation=cv2.INTER_AREA), (w, h)

    def _paste(self, img, idx, pred_u8):
        xmin, ymin, xmax, ymax = self.bboxes[idx]
        crop, (w, h) = self._crop(img, self.bboxes[idx])
        crop[4:4 + C.IMAGE, 4:4 + C.IMAGE] = pred_u8
        img[ymin:ymax, xmin:xmax] = cv2.resize(crop, (w, h))
        return img

    def predict(self, res_idx: int, qaud: np.ndarray) -> np.ndarray:
        """One frame: resource index + quantized [40,768] audio window -> 144x144x3 uint8 BGR."""
        y = self.visual(self.inputs_q[res_idx][None], qaud[None])[0]
        if self.out_lut is not None:
            u8 = self.out_lut[y.astype(np.int32) + self.out_off]
        else:
            u8 = np.clip(y * 255.0, 0, 255).astype(np.uint8)
        return u8.transpose(1, 2, 0)

    def render(self, audio_path: str, out_path: str, crf: int = 20, preset: str = "veryfast",
               progress=None) -> dict:
        t0 = time.time()
        wav = C.read_audio_16k(audio_path)
        feats = self.features(wav)
        t_audio = time.time() - t0
        n = len(feats)
        qfeats = self.visual.quantize(self.aud_name, feats)
        qpad = np.pad(qfeats, ((C.HALF_WINDOW, C.HALF_WINDOW), (0, 0), (0, 0)), constant_values=self.aud_zero)

        tmp_wav = out_path + ".16k.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", audio_path, "-ac", "1", "-ar", "16000", tmp_wav], check=True)
        enc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{self.width}x{self.height}", "-r", str(C.FPS), "-i", "-", "-i", tmp_wav,
             "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", out_path],
            stdin=subprocess.PIPE)
        frames_q: queue.Queue = queue.Queue(maxsize=16)

        def writer():
            while True:
                fr = frames_q.get()
                if fr is None:
                    break
                enc.stdin.write(fr.tobytes())

        wt = threading.Thread(target=writer, daemon=True)
        wt.start()
        picker = PingPong(self.n_frames)
        order = [picker.next() for _ in range(n)]
        t_model = 0.0
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = deque(pool.submit(cv2.imread, self.frame_paths[order[i]]) for i in range(min(8, n)))
            for i in range(n):
                img = pending.popleft().result()
                if i + 8 < n:
                    pending.append(pool.submit(cv2.imread, self.frame_paths[order[i + 8]]))
                tm = time.time()
                pred = self.predict(order[i], qpad[i:i + 2 * C.HALF_WINDOW].reshape(4 * C.HALF_WINDOW, -1))
                t_model += time.time() - tm
                frames_q.put(self._paste(img, order[i], pred))
                if progress and (i % 25 == 0 or i == n - 1):
                    progress(i + 1, n)
        frames_q.put(None)
        wt.join()
        enc.stdin.close()
        enc.wait()
        os.remove(tmp_wav)
        total = time.time() - t0
        dur = len(wav) / C.SR
        return {"frames": n, "audio_seconds": round(dur, 2), "audio_encoder_s": round(t_audio, 2),
                "visual_ms_per_frame": round(1000 * t_model / max(1, n), 2), "total_s": round(total, 2),
                "realtime_factor": round(dur / total, 2), "out": out_path}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["render", "features"])
    ap.add_argument("--bundle", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.mode == "features":
        eng = FeatherTalkLite(a.bundle, a.threads, load_visual=False)
        f = eng.features(C.read_audio_16k(a.audio))
        np.save(a.out, f)
        print(json.dumps({"features": list(f.shape), "out": a.out}))
    else:
        eng = FeatherTalkLite(a.bundle, a.threads)
        stats = eng.render(a.audio, a.out, progress=lambda i, n: print(f"\r  frame {i}/{n}", end="", flush=True))
        print()
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
