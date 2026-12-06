"""Quantization-aware self-distillation for DistilHuBERT -> pure int8 LiteRT.

Why: post-training int8 of DistilHuBERT's waveform CNN front end destroys most of
the signal (per-tensor int8 activations + per-channel GroupNorm). Here a student
copy is fine-tuned with simulated int8 (weights per-channel, activations per-tensor,
straight-through gradients) to reproduce the frozen float teacher. The resulting
float weights are then converted + statically quantized by LiteRT.

Usage (GPU or CPU):
  python qat_audio.py --librispeech val.parquet --audio my_video.wav --out distil_qat.pt --max_minutes 15
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_core as C  # noqa: E402


class ActFQ(nn.Module):
    """Per-tensor asymmetric int8 fake-quant with EMA min/max (what LiteRT static int8 does)."""

    def __init__(self, momentum=0.01):
        super().__init__()
        self.register_buffer("lo", torch.tensor(0.0))
        self.register_buffer("hi", torch.tensor(0.0))
        self.register_buffer("init", torch.tensor(0))
        self.m = momentum
        self.enabled = True

    def forward(self, x):
        if not self.enabled or not torch.is_floating_point(x):
            return x
        if self.training:
            with torch.no_grad():
                lo, hi = x.detach().min().float(), x.detach().max().float()
                if self.init == 0:
                    self.lo.copy_(lo); self.hi.copy_(hi); self.init.fill_(1)
                else:
                    self.lo.lerp_(lo, self.m); self.hi.lerp_(hi, self.m)
        lo, hi = torch.minimum(self.lo, torch.zeros_like(self.lo)), torch.maximum(self.hi, torch.zeros_like(self.hi))
        scale = ((hi - lo) / 255.0).clamp_min(1e-8)
        zp = (-128 - torch.round(lo / scale)).clamp(-128, 127).to(torch.int32)
        return torch.fake_quantize_per_tensor_affine(x.float(), scale.float(), zp, -128, 127).to(x.dtype)


def _weight_fq(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric int8 fake-quant (LiteRT's weight scheme)."""
    flat = w.detach().reshape(w.shape[0], -1).abs().amax(1)
    scale = (flat / 127.0).clamp_min(1e-12).float()
    zp = torch.zeros(w.shape[0], dtype=torch.int32, device=w.device)
    return torch.fake_quantize_per_channel_affine(w.float(), scale, zp, 0, -127, 127).to(w.dtype)


class QATWrap:
    """Installs fake quant on every leaf module output and on conv/linear weights."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.fqs = nn.ModuleList()
        self.handles = []
        self.input_fq = ActFQ()
        self.fqs.append(self.input_fq)
        for name, mod in model.named_modules():
            if len(list(mod.children())) == 0 and not isinstance(mod, nn.Dropout):
                fq = ActFQ()
                self.fqs.append(fq)
                self.handles.append(mod.register_forward_hook(lambda m, i, o, fq=fq: fq(o) if torch.is_tensor(o) else o))
            if isinstance(mod, (nn.Conv1d, nn.Linear)):
                self.handles.append(mod.register_forward_pre_hook(self._wpre))
                self.handles.append(mod.register_forward_hook(self._wpost))
        self.fqs.to(next(model.parameters()).device)

    @staticmethod
    def _wpre(mod, inp):
        if hasattr(mod, "parametrizations"):
            return None   # weight-normed pos conv: leave (LiteRT folds it into a constant)
        mod._w_float = mod.weight
        q = _weight_fq(mod.weight)
        del mod._parameters["weight"]
        mod.weight = q
        return None

    @staticmethod
    def _wpost(mod, inp, out):
        if hasattr(mod, "_w_float"):
            del mod.weight
            mod._parameters["weight"] = mod._w_float
            del mod._w_float
        return out

    def __call__(self, wav):
        return C.distil_forward(self.model, self.input_fq(wav))

    def train(self, flag=True):
        self.model.train(flag); self.fqs.train(flag)
        for m in self.model.modules():           # keep dropout off: we distil, not regularise
            if isinstance(m, nn.Dropout):
                m.eval()

    def remove(self):
        for h in self.handles:
            h.remove()


def equalize_first_conv(model, windows: np.ndarray):
    """Exact (up to GroupNorm eps) rebalancing: conv0 channels -> unit std before GroupNorm."""
    conv0 = model.feature_extractor.conv_layers[0].conv
    dev = conv0.weight.device
    with torch.no_grad():
        y = conv0(torch.from_numpy(windows[:8]).to(dev)[:, None])
        std = y.float().std(dim=(0, 2)).clamp_min(1e-8)
        conv0.weight.div_(std[:, None, None])
    return model


def windows_from_wav(wav: np.ndarray) -> np.ndarray:
    w, _ = C.make_windows(wav)
    rms = np.sqrt((w ** 2).mean(1))
    return w[rms > 1e-3]          # drop near-silent windows (nothing to learn)


def collect_windows(paths):
    out = []
    for p in paths:
        try:
            out.append(windows_from_wav(C.read_audio_16k(p)))
        except Exception as e:  # noqa: BLE001
            print("[qat] skip", p, e)
    return np.concatenate(out).astype(np.float16) if out else np.zeros((0, C.WIN_SAMPLES), np.float16)


def librispeech_windows(parquet: str, max_utts: int, eval_speakers: int, max_windows: int = 2000):
    """English speech from a LibriSpeech parquet shard. Last `eval_speakers` speakers held out."""
    import io

    import pyarrow.parquet as pq
    import soundfile as sf

    table = pq.read_table(parquet, columns=["audio", "speaker_id"])
    speakers = table.column("speaker_id").to_numpy()
    held = set(sorted(set(speakers.tolist()))[-eval_speakers:]) if eval_speakers else set()
    audio = table.column("audio")
    train, ev = [], []
    order = np.random.RandomState(0).permutation(len(speakers))[:max_utts]
    n_tr = n_ev = 0
    for i in order:
        held_out = speakers[i] in held
        if (held_out and n_ev >= 64) or (not held_out and n_tr >= max_windows):
            continue
        x, sr = sf.read(io.BytesIO(audio[int(i)].as_py()["bytes"]), dtype="float32")
        if sr != C.SR or x.ndim != 1:
            continue
        w = windows_from_wav(x).astype(np.float16)          # float16 storage: half the RAM
        (ev if held_out else train).append(w)
        n_ev += len(w) if held_out else 0
        n_tr += 0 if held_out else len(w)
    del table, audio
    cat = lambda l: np.concatenate(l) if l else np.zeros((0, C.WIN_SAMPLES), np.float16)  # noqa: E731
    return cat(train), cat(ev)


def cos_mean(a, b):
    a = a.reshape(-1, a.shape[-1]); b = b.reshape(-1, b.shape[-1])
    return float(F.cosine_similarity(a.float(), b.float(), dim=-1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", nargs="*", default=[], help="extra speech files (e.g. your training video)")
    ap.add_argument("--librispeech", default="", help="LibriSpeech parquet shard (English speech)")
    ap.add_argument("--ls_max_utts", type=int, default=2703)
    ap.add_argument("--max_windows", type=int, default=2000, help="LibriSpeech windows kept in RAM (float16)")
    ap.add_argument("--eval_speakers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib_out", default="", help="save calibration windows (.npy) for LiteRT export")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--max_minutes", type=float, default=15.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = [f for pat in args.audio for f in (sorted(glob.glob(pat)) or [pat])]
    own = collect_windows(files)
    ls_tr, ls_ev = (librispeech_windows(args.librispeech, args.ls_max_utts, args.eval_speakers, args.max_windows)
                    if args.librispeech else (np.zeros((0, C.WIN_SAMPLES), np.float16),) * 2)
    # hold out the last 1/8 of your own audio too
    n_own_ev = len(own) // 8
    own_tr, own_ev = own[: len(own) - n_own_ev], own[len(own) - n_own_ev:]
    wins = np.concatenate([ls_tr, own_tr])
    del ls_tr
    # sampling weights: your own voice is drawn ~2x as often as any LibriSpeech window
    pw = np.ones(len(wins)); pw[len(wins) - len(own_tr):] = 2.0; pw /= pw.sum()
    n_ls = len(wins) - len(own_tr)
    ev = np.concatenate([ls_ev[:48], own_ev[:16]]).astype(np.float32)
    if len(ev) == 0:
        ev = wins[-4:]
    print(f"[qat] train windows {len(wins)} (librispeech {n_ls}, yours {len(own_tr)})  "
          f"eval windows {len(ev)}  device {dev}", flush=True)
    if args.calib_out:
        rs = np.random.RandomState(1)
        pick = np.concatenate([rs.choice(n_ls, min(48, n_ls), replace=False) if n_ls else [],
                               n_ls + rs.choice(len(own_tr), min(48, len(own_tr)), replace=False) if len(own_tr) else []]).astype(int)
        np.save(args.calib_out, (wins[pick] if len(pick) else wins[:64]).astype(np.float32))
        np.save(args.calib_out.replace(".npy", "_eval.npy"), ev)

    teacher = C.load_distilhubert(dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = C.load_distilhubert(dev)
    equalize_first_conv(student, wins[np.random.RandomState(2).choice(len(wins), min(8, len(wins)), replace=False)].astype(np.float32))
    q = QATWrap(student)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    @torch.no_grad()
    def evaluate():
        q.train(False)
        s, t = [], []
        for i in range(0, len(ev), 4):
            x = torch.from_numpy(ev[i:i + 4]).to(dev)
            s.append(q(x)); t.append(C.distil_forward(teacher, x))
        return cos_mean(torch.cat(s), torch.cat(t))

    q.train(True)
    with torch.no_grad():                       # warm up the activation observers
        for i in range(0, min(len(wins), 32), 4):
            q(torch.from_numpy(wins[i:i + 4].astype(np.float32)).to(dev))
    before = evaluate()
    print(f"[qat] simulated-int8 cosine vs float BEFORE: {before:.4f}", flush=True)

    budget = args.max_minutes * 60.0
    t0 = time.time(); step = 0; last_print = t0
    while step < args.steps:
        frac = (time.time() - t0) / budget
        if frac >= 1.0:
            break
        lr = args.lr * (min(1.0, frac / 0.03) if frac < 0.03 else 0.5 * (1 + np.cos(np.pi * (frac - 0.03) / 0.97)))
        for g in opt.param_groups:
            g["lr"] = max(lr, args.lr * 0.02)
        q.train(True)
        idx = np.random.choice(len(wins), args.batch, p=pw)
        x = torch.from_numpy(wins[idx].astype(np.float32)).to(dev)
        x = x * torch.empty(len(idx), 1, device=dev).uniform_(0.3, 1.5)   # loudness robustness
        with torch.no_grad():
            tgt = C.distil_forward(teacher, x)
        out = q(x)
        loss = F.mse_loss(out.float(), tgt.float()) + (1 - F.cosine_similarity(out.float(), tgt.float(), dim=-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if time.time() - last_print > max(30.0, budget / 12):
            last_print = time.time()
            print(f"[qat] {100 * frac:5.1f}%  step {step}  loss {loss.item():.4f}  eval cos {evaluate():.4f}", flush=True)

    after = evaluate()
    print(f"[qat] done: {step} steps. simulated-int8 cosine {before:.4f} -> {after:.4f}", flush=True)
    q.remove()
    student.eval()
    torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()}, args.out)
    C.write_json(os.path.splitext(args.out)[0] + "_report.json",
                 {"steps": step, "sim_int8_cos_before": before, "sim_int8_cos_after": after})
    print(f"[qat] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
