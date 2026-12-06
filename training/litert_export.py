"""PyTorch -> LiteRT (.tflite) -> full int8 (int8 weights AND int8 activations), with checks.

Runs inside the isolated LiteRT environment (litert-torch + litert-quantizer).

  python litert_export.py audio  --weights distil_qat.pt --calib calib.npy --eval calib_eval.npy --out_dir litert/
  python litert_export.py visual --ckpt last.pth --repo FeatherTalk --calib vis_calib.npz --out_dir litert/
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_core as C  # noqa: E402


def convert(module, sample, path):
    import litert_torch

    litert_torch.convert(module.eval(), sample).export(path)
    return path


def quantize_int8(fp32_path, calib_inputs, out_path):
    """calib_inputs: list of tuples of float arrays, in signature input order."""
    from ai_edge_litert.interpreter import Interpreter
    from litert_quantizer import quantizer, recipe

    names = list(Interpreter(fp32_path).get_signature_runner().get_input_details())
    data = [{n: np.ascontiguousarray(x, dtype=np.float32) for n, x in zip(names, s)} for s in calib_inputs]
    qt = quantizer.Quantizer(fp32_path)
    qt.load_quantization_recipe(recipe.static_wi8_ai8())
    res = qt.quantize(qt.calibrate({"serving_default": data}))
    with open(out_path, "wb") as f:
        f.write(bytes(res.quantized_model))
    return out_path


def census(path):
    """How many ops actually run on integer tensors."""
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(path)
    it.allocate_tensors()
    td = {t["index"]: t for t in it.get_tensor_details()}
    total, integer, fl = 0, 0, collections.Counter()
    for op in it._get_ops_details():
        if op["op_name"] in ("QUANTIZE", "DEQUANTIZE"):
            continue
        ins = [td[i]["dtype"] for i in op["inputs"] if i >= 0]
        total += 1
        if ins and all(np.issubdtype(d, np.integer) for d in ins):
            integer += 1
        else:
            fl[op["op_name"]] += 1
    io_types = {d["name"]: np.dtype(d["dtype"]).name for d in it.get_input_details() + it.get_output_details()}
    return {"ops": total, "integer_ops": integer, "float_ops": dict(fl), "io": io_types,
            "size_mb": round(os.path.getsize(path) / 2**20, 2)}


def bench(runner_cls, path, inputs, threads, reps=10):
    r = runner_cls(path, threads)
    q = [r.quantize(n, x) for n, x in zip(r.in_names, inputs)]
    r(*q)
    t = time.time()
    for _ in range(reps):
        r(*q)
    return round(1000 * (time.time() - t) / reps, 2)


def cos(a, b):
    a = a.reshape(-1, a.shape[-1]); b = b.reshape(-1, b.shape[-1])
    return float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)).mean())


def psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d[..., mask[0]:mask[1], mask[2]:mask[3]].mean() if mask else d.mean()
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def do_audio(a):
    from lite_engine import LiteRunner

    teacher = C.load_distilhubert()
    student = C.load_distilhubert()
    if a.weights:
        student.load_state_dict(torch.load(a.weights, map_location="cpu"))
    wrap = C.DistilHubertWindow.build(student)
    fp32 = convert(wrap, (torch.zeros(1, C.WIN_SAMPLES),), os.path.join(a.out_dir, "audio_fp32.tflite"))
    calib = np.load(a.calib)
    out = quantize_int8(fp32, [(calib[i:i + 1],) for i in range(len(calib))], os.path.join(a.out_dir, "audio_int8.tflite"))
    ev = np.load(a.eval)[:24]
    r = LiteRunner(out, a.threads)
    q = np.stack([r.dequantize(r(r.quantize(r.in_names[0], ev[i:i + 1])))[0] for i in range(len(ev))])
    with torch.no_grad():
        ref = torch.cat([C.distil_forward(teacher, torch.from_numpy(ev[i:i + 4])) for i in range(0, len(ev), 4)]).numpy()
        stu = torch.cat([C.distil_forward(student, torch.from_numpy(ev[i:i + 4])) for i in range(0, len(ev), 4)]).numpy()
    plain = None
    if a.compare_plain:      # what you would get WITHOUT quantization-aware training
        pfp = convert(C.DistilHubertWindow.build(teacher), (torch.zeros(1, C.WIN_SAMPLES),), os.path.join(a.out_dir, "_plain_fp32.tflite"))
        pq = quantize_int8(pfp, [(calib[i:i + 1],) for i in range(len(calib))], os.path.join(a.out_dir, "_plain_int8.tflite"))
        rp = LiteRunner(pq, a.threads)
        plain = cos(np.stack([rp.dequantize(rp(rp.quantize(rp.in_names[0], ev[i:i + 1])))[0] for i in range(len(ev))]), ref)
        for p in (pfp, pq):
            os.remove(p)
    rep = {
        "model": "DistilHuBERT (ntu-spml/distilhubert), 5 s windows",
        "int8": census(out), "fp32_size_mb": round(os.path.getsize(fp32) / 2**20, 2),
        "cosine_int8_vs_original_float": round(cos(q, ref), 4),
        "cosine_qat_float_vs_original_float": round(cos(stu, ref), 4),
        "cosine_plain_ptq_int8_vs_original_float": None if plain is None else round(plain, 4),
        "ms_per_5s_window": {"fp32": bench(LiteRunner, fp32, [ev[:1]], a.threads),
                             "int8": bench(LiteRunner, out, [ev[:1]], a.threads)},
        "threads": a.threads,
    }
    if not a.keep_fp32:
        os.remove(fp32)
    C.write_json(os.path.join(a.out_dir, "audio_report.json"), rep)
    print(json.dumps(rep, indent=2))


def do_visual(a):
    from lite_engine import LiteRunner

    C.add_repo(a.repo)
    net, _ = C.load_ckpt_model(a.ckpt)
    d = np.load(a.calib)
    img, aud = d["img"].astype(np.float32) / 255.0, d["aud"].astype(np.float32)
    n_cal = int(len(img) * 0.75)
    fp32 = convert(net, (torch.zeros(1, 6, C.IMAGE, C.IMAGE), torch.zeros(1, 4 * C.HALF_WINDOW, aud.shape[-1])),
                   os.path.join(a.out_dir, "visual_fp32.tflite"))
    out = quantize_int8(fp32, [(img[i:i + 1], aud[i:i + 1]) for i in range(n_cal)], os.path.join(a.out_dir, "visual_int8.tflite"))
    r = LiteRunner(out, a.threads)
    ev = range(n_cal, len(img))
    q = np.stack([r.dequantize(r(r.quantize(r.in_names[0], img[i:i + 1]), r.quantize(r.in_names[1], aud[i:i + 1])))[0] for i in ev])
    with torch.no_grad():
        ref = net(torch.from_numpy(img[n_cal:]), torch.from_numpy(aud[n_cal:])).numpy()
    rect = tuple(json.load(open(a.config))["mouth_fill_rect"]) if a.config else None
    rep = {
        "model": "FeatherTalk visual UNet 144x144 (audio adapter widened to 768)",
        "int8": census(out), "fp32_size_mb": round(os.path.getsize(fp32) / 2**20, 2),
        "psnr_int8_vs_float_db": round(psnr(q, ref), 2),
        "psnr_int8_vs_float_mouth_db": round(psnr(q, ref, rect), 2) if rect else None,
        "ms_per_frame": {"fp32": bench(LiteRunner, fp32, [img[:1], aud[:1]], a.threads),
                         "int8": bench(LiteRunner, out, [img[:1], aud[:1]], a.threads),
                         "int8_1thread": bench(LiteRunner, out, [img[:1], aud[:1]], 1)},
        "threads": a.threads,
    }
    if not a.keep_fp32:
        os.remove(fp32)
    C.write_json(os.path.join(a.out_dir, "visual_report.json"), rep)
    print(json.dumps(rep, indent=2))


class _Enc(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, img):
        return self.net.encode_image(img)


class _Dec(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x1, x2, x3, x4, x5, aud):
        return self.net.decode_features(x1, x2, x3, x4, x5, aud)


def do_visual_split(a):
    """Encoder / decoder as two int8 models (jade_talker caches the encoder output per resource frame)."""
    C.add_repo(a.repo)
    net, _ = C.load_ckpt_model(a.ckpt)
    d = np.load(a.calib)
    img, aud = d["img"].astype(np.float32) / 255.0, d["aud"].astype(np.float32)
    n_cal = int(len(img) * 0.75)
    enc, dec = _Enc(net).eval(), _Dec(net).eval()
    with torch.no_grad():
        feats = [f.numpy() for f in enc(torch.from_numpy(img))]
    z = torch.zeros(1, 6, C.IMAGE, C.IMAGE)
    with torch.no_grad():
        zf = enc(z)
    e32 = convert(enc, (z,), os.path.join(a.out_dir, "visual_encoder_fp32.tflite"))
    d32 = convert(dec, (*zf, torch.zeros(1, 4 * C.HALF_WINDOW, aud.shape[-1])),
                  os.path.join(a.out_dir, "visual_decoder_fp32.tflite"))
    eq = quantize_int8(e32, [(img[i:i + 1],) for i in range(n_cal)], os.path.join(a.out_dir, "visual_encoder_int8.tflite"))
    dq = quantize_int8(d32, [tuple(f[i:i + 1] for f in feats) + (aud[i:i + 1],) for i in range(n_cal)],
                       os.path.join(a.out_dir, "visual_decoder_int8.tflite"))
    rep = {"encoder": census(eq), "decoder": census(dq)}
    if not a.keep_fp32:
        os.remove(e32)
        os.remove(d32)
    C.write_json(os.path.join(a.out_dir, "visual_split_report.json"), rep)
    print(json.dumps(rep, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["audio", "visual", "visual_split"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--keep_fp32", action="store_true")
    ap.add_argument("--weights", default="")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--eval", default="")
    ap.add_argument("--compare_plain", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--repo", default="")
    ap.add_argument("--config", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.set_num_threads(a.threads)
    {"audio": do_audio, "visual": do_visual, "visual_split": do_visual_split}[a.what](a)


if __name__ == "__main__":
    main()
