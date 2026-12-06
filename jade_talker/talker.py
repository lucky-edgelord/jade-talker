"""High-level API.

    import jade_talker as jt
    av = jt.Talker("bundle/")                       # int8 LiteRT on CPU (default)
    av = jt.Talker("bundle/", backend="torch")      # CUDA / MPS (needs visual.pth in the bundle)

    # streaming: push TTS / voice chunks as they arrive
    s = av.session(sr=24000)
    for chunk in tts_stream:
        for t, frame in s.push(chunk):   # t = seconds into the audio this frame belongs to
            show(frame)                  # play the audio delayed by s.latency_s
    for t, frame in s.flush():
        show(frame)

    av.render("speech.wav", "out.mp4")   # offline file -> mp4 with audio
    frame = av.idle()                    # next listening/idle frame (no audio)

Speed tricks wired in here: int8 audio tokens re-quantised to the visual input with a LUT
(no float round-trip), silence frames served from a per-resource-frame cache, the audio encoder
runs on a worker thread in parallel with rendering, and compositing can be skipped entirely
(output="patch": you get the 144 px patch + where to paste it).
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from typing import Iterable, Iterator, List, Optional, Tuple

import numpy as np

from .audio_io import StreamResampler, read_audio_16k, to_float, write_wav
from .core import FPS, HALF_WINDOW, HOP, SR, WIN_SAMPLES, PingPong, StreamWindower, make_windows, stitch_windows
from .frames import Resources
from .lite import LiteRunner, requant_lut
from .visual import LiteVisual, TorchVisual

W = 2 * HALF_WINDOW  # frames of context per output frame -> 40 tokens


class AudioEncoder:
    def __init__(self, path, threads=None):
        self.m = LiteRunner(path, threads)
        self.name = self.m.in_names[0]

    def tokens_q(self, window):
        """(WIN_SAMPLES,) float -> (250, 768) in the model's output dtype (int8)."""
        return np.array(self.m(self.m.quantize(self.name, window[None]))[0])

    def dequantize(self, q):
        return self.m.dequantize(q)


class Talker:
    def __init__(self, bundle_dir: str, backend: str = "auto", threads: Optional[int] = None, device=None,
                 reference="self", silence_db: Optional[float] = -50.0, stream_core_tokens: int = 50,
                 stream_right_tokens: int = 50, cache_mb: int = 512, gpu_delegate: bool = False, cache_dir=None,
                 workers: Optional[int] = None, split: bool = False):
        self.dir = bundle_dir
        self.cfg = json.load(open(os.path.join(bundle_dir, "config.json")))
        self.threads = threads or os.cpu_count() or 1
        self.res = Resources(bundle_dir, self.cfg["mouth_fill_rect"], reference=reference, cache_dir=cache_dir)
        self.audio = AudioEncoder(os.path.join(bundle_dir, self.cfg["audio_model"]), self.threads)
        if backend == "auto":
            backend = "litert"
            try:
                import torch

                if (torch.cuda.is_available() or torch.backends.mps.is_available()) and \
                        os.path.exists(os.path.join(bundle_dir, self.cfg.get("torch_model", "visual.pth"))):
                    backend = "torch"
            except ImportError:
                pass
        if backend == "torch":
            self.visual = TorchVisual(os.path.join(bundle_dir, self.cfg.get("torch_model", "visual.pth")),
                                      self.res, device=device)
            self.lut = None
        else:
            self.visual = LiteVisual(bundle_dir, self.cfg, self.res, self.threads, gpu_delegate, cache_mb, workers, split)
            self.lut = requant_lut(self.audio.m, self.audio.m.out_name, self.visual.out, self.visual.aud_name)
        self.backend = backend
        self.core, self.right = stream_core_tokens, stream_right_tokens
        self.silence_amp = None if silence_db is None else 10 ** (silence_db / 20)
        self.walk = PingPong(self.res.n)
        # features of digital silence (used for padding and the silence cache)
        zq = self.audio.tokens_q(np.zeros(WIN_SAMPLES, np.float32))
        self.silence_tok = self._to_visual(zq[100:102])  # 2 tokens (one frame) from the window centre
        self.silence_win = np.repeat(self.silence_tok[None], W, 0).reshape(2 * W, -1)
        self._silence_cache = {}
        # zero features = what training/offline pad missing context with
        self.pad_tok = np.asarray(self.visual.quantize_audio(np.zeros((1, self.silence_tok.shape[-1]), np.float32)))

    # ------------------------------------------------------------------ helpers
    def _to_visual(self, tok_q):
        """audio-model output tokens -> visual-model audio input (int8 LUT or float)."""
        if self.lut is not None:
            return self.lut[tok_q.astype(np.int16) + 128]
        f = self.audio.dequantize(tok_q)
        return self.visual.quantize_audio(f)

    def _silent_patch(self, idx):
        p = self._silence_cache.get(idx)
        if p is None:
            p = self._silence_cache[idx] = self.visual.predict([idx], self.silence_win[None])[0]
        return p

    def _render_frames(self, idx_list, wins, silent, output):
        need = [k for k, s in enumerate(silent) if not s]
        patches = [None] * len(idx_list)
        if need:
            got = self.visual.predict([idx_list[k] for k in need], np.stack([wins[k] for k in need]))
            for k, p in zip(need, got):
                patches[k] = p
        out = []
        for k, i in enumerate(idx_list):
            p = patches[k] if patches[k] is not None else self._silent_patch(i)
            if output == "patch":
                out.append((i, p, self.res.rects[i]))
            else:
                out.append(self.res.compose(i, p))
        return out

    def idle(self, output="frame"):
        """Next frame while not speaking (listening). Cached after the first loop: ~free."""
        i = self.walk.next()
        p = self._silent_patch(i)
        return (i, p, self.res.rects[i]) if output == "patch" else self.res.compose(i, p)

    def warmup(self, seconds: float = 0.0):
        """Optionally pre-compute silence patches / encoder cache for the first `seconds` of loop."""
        n = min(self.res.n, int(seconds * FPS)) if seconds else 0
        if hasattr(self.visual, "precompute"):
            self.visual.precompute(range(n))
        for i in range(n):
            self._silent_patch(i)

    # ------------------------------------------------------------------ streaming
    def session(self, sr: int = SR, output: str = "frame", exact: bool = False):
        """exact=True uses the training-identical 3 s windows (higher latency, cheapest)."""
        return Session(self, sr, output, exact)

    def stream(self, chunks: Iterable[np.ndarray], sr: int = SR, output: str = "frame",
               exact: bool = False) -> Iterator[Tuple[float, object]]:
        """Generator over (t, frame). Audio encoding runs on a worker thread, overlapping rendering."""
        s = self.session(sr, output, exact)
        q: "queue.Queue" = queue.Queue(maxsize=4)

        def producer():
            try:
                for c in chunks:
                    q.put(s._ingest(c))
                q.put(s._ingest_flush())
            finally:
                q.put(None)

        th = threading.Thread(target=producer, daemon=True)
        th.start()
        while True:
            item = q.get()
            if item is None:
                break
            for r in s._emit(final=item == "FLUSH"):
                yield r
        th.join()

    # ------------------------------------------------------------------ offline
    def render(self, audio, out_path: str, sr: Optional[int] = None, crf: int = 20, preset: str = "veryfast") -> dict:
        """audio: file path or array (+ sr). Writes H.264/AAC mp4. Returns timing stats."""
        t0 = time.time()
        wav = read_audio_16k(audio) if isinstance(audio, (str, os.PathLike)) else self._to16k(audio, sr)
        s = self.session(SR, "frame", exact=True)
        s._ingest(wav)
        s._ingest_flush()
        t_a = time.time() - t0
        tmp = out_path + ".tmp.wav"
        write_wav(tmp, wav, SR)
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                                f"{self.res.w}x{self.res.h}", "-r", str(FPS), "-i", "-", "-i", tmp, "-map", "0:v",
                                "-map", "1:a", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", out_path],
                               stdin=subprocess.PIPE)
        n = 0
        t_r = time.time()
        for _, fr in s._emit(final=True):
            enc.stdin.write(fr.tobytes())
            n += 1
        enc.stdin.close()
        enc.wait()
        os.remove(tmp)
        dur = len(wav) / SR
        tot = time.time() - t0
        return {"frames": n, "audio_s": round(dur, 2), "audio_encoder_s": round(t_a, 2),
                "render_ms_per_frame": round(1000 * (time.time() - t_r) / max(n, 1), 2), "total_s": round(tot, 2),
                "realtime_factor": round(dur / tot, 2), "silent_frames": s.n_silent, "out": out_path}

    @staticmethod
    def _to16k(x, sr):
        x = to_float(x)
        if sr in (None, SR):
            return x
        r = StreamResampler(sr)
        return np.concatenate([r(x), r.flush()])[: int(round(len(x) * SR / sr))]


class Session:
    """Incremental audio -> frames. push(chunk) / flush() return [(t_seconds, frame), ...]."""

    def __init__(self, talker: Talker, sr: int, output: str, exact: bool):
        self.t = talker
        self.output = output
        self.res = StreamResampler(sr) if sr != SR else None
        core, right = (150, 50) if exact else (talker.core, talker.right)
        self.win = StreamWindower(core, right)
        self.tokens: List[np.ndarray] = []   # visual-ready tokens, in order
        self.rms: List[np.ndarray] = []      # per-token RMS of the waveform (silence detection)
        self.tok0 = 0                        # absolute index of tokens[0]
        self.n_tok = 0
        self.total = None
        self.next_frame = 0
        self.n_silent = 0
        self._wav = np.zeros(0, np.float32)
        self._wav0 = 0
        self._lock = threading.Lock()

    @property
    def latency_s(self) -> float:
        """Minimum audio look-ahead the renderer needs (play audio at least this much delayed)."""
        return (self.win.right + self.win.core) * HOP / SR

    # -- stage 1: audio -> tokens (thread-safe, can run on a worker thread)
    def _ingest(self, chunk):
        x = to_float(chunk)
        if self.res is not None:
            x = self.res(x)
        self._push_wav(x)
        self._run(self.win.push(x))
        return "DATA"

    def _ingest_flush(self):
        if self.res is not None:
            x = self.res.flush()
            self._push_wav(x)
            self._run(self.win.push(x))
        wins, total = self.win.flush()
        self._run(wins)
        with self._lock:
            self.total = total
        return "FLUSH"

    def _push_wav(self, x):
        with self._lock:
            self._wav = np.concatenate([self._wav, x])

    def _run(self, wins):
        sl = self.win.core_slice()
        for first_tok, w in wins:
            tq = self.t.audio.tokens_q(w)[sl]
            vis = self.t._to_visual(tq)
            # per-token RMS of the waveform that token covers (centre 20 ms)
            with self._lock:
                rms = []
                for k in range(first_tok, first_tok + len(vis)):
                    a = k * HOP - self._wav0
                    seg = self._wav[max(a, 0): max(a + HOP, 0)]
                    rms.append(float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0)
                self.tokens.append(vis)
                self.rms.append(np.asarray(rms, np.float32))
                self.n_tok += len(vis)

    # -- stage 2: tokens -> frames
    def _emit(self, final=False):
        with self._lock:
            if not self.tokens:
                return []
            toks = np.concatenate(self.tokens)
            rms = np.concatenate(self.rms) if self.rms else np.zeros(0, np.float32)
            self.tokens, self.rms = [toks], [rms]
            total = self.total
        if total is not None:  # tokens past the end of the audio come from zero padding: drop them
            total = 2 * (total // 2)  # whole frames only, like stitch_windows
            toks = toks[: max(total - self.tok0, 0)]
            rms = rms[: max(total - self.tok0, 0)]
        avail = self.tok0 + len(toks)
        n_frames_total = (total // 2) if (final and total is not None) else None
        ids = []
        f = self.next_frame
        while True:
            if n_frames_total is not None:
                if f >= n_frames_total:
                    break
            elif 2 * f + W > avail:  # tokens [2f-W, 2f+W) needed
                break
            ids.append(f)
            f += 1
        if not ids:
            return []
        pad_tok = self.t.pad_tok
        wins, silent, idxs = [], [], []
        for fr in ids:
            a, b = 2 * fr - W - self.tok0, 2 * fr + W - self.tok0
            lo, hi = max(a, 0), min(b, len(toks))
            body = toks[lo:hi]
            pre = np.repeat(pad_tok, lo - a, 0) if lo > a else body[:0]
            post = np.repeat(pad_tok, b - hi, 0) if b > hi else body[:0]
            wins.append(np.concatenate([pre, body, post]))
            seg = rms[max(lo, 0):max(hi, 0)]
            silent.append(self.t.silence_amp is not None and (len(seg) == 0 or seg.max() < self.t.silence_amp))
            idxs.append(self.t.walk.next())
        self.n_silent += sum(silent)
        frames = self.t._render_frames(idxs, wins, silent, self.output)
        self.next_frame = f
        # forget tokens no future frame needs
        drop = 2 * self.next_frame - W - self.tok0
        if drop > 0:
            with self._lock:
                self.tokens = [self.tokens[0][drop:]]
                self.rms = [self.rms[0][drop:]]
            self.tok0 += drop
            with self._lock:
                cut = self.tok0 * HOP - self._wav0 - HOP
                if cut > 0:
                    self._wav = self._wav[cut:]
                    self._wav0 += cut
        return [(fr / FPS, img) for fr, img in zip(ids, frames)]

    def push(self, chunk):
        self._ingest(chunk)
        return self._emit()

    def flush(self):
        self._ingest_flush()
        return self._emit(final=True)
