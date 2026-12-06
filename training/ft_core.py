"""FeatherTalk x DistilHuBERT core.

Shared by preprocessing, training and LiteRT export so that the audio features
used for training are computed EXACTLY the way the int8 LiteRT engine computes
them at inference time (same fixed windows, same padding, same stitching).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

SR = 16000          # audio sample rate
HOP = 320           # 20 ms per audio token
KERNEL = 400        # HuBERT conv receptive field
FPS = 25            # video frames per second -> 2 audio tokens per frame
HALF_WINDOW = 10    # +/-10 video frames of audio context -> 40 tokens per frame

# DistilHuBERT is run in fixed 5 s windows (static shape = LiteRT friendly).
# Only the middle 3 s of each window is kept; 1 s each side is context.
WIN_TOKENS = 250
CTX_TOKENS = 50
CORE_TOKENS = WIN_TOKENS - 2 * CTX_TOKENS
WIN_SAMPLES = (WIN_TOKENS - 1) * HOP + KERNEL      # 80,080 samples
DISTIL_ID = "ntu-spml/distilhubert"
DISTIL_DIM = 768

IMAGE = 144
CROP = 152


def add_repo(repo_dir: str) -> None:
    repo_dir = os.path.abspath(repo_dir)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


# --------------------------------------------------------------------------- audio
def expected_tokens(num_samples: int) -> int:
    return max(0, (num_samples - (KERNEL - HOP)) // HOP)


def make_windows(wav: np.ndarray) -> tuple[np.ndarray, int]:
    """Cut a 16 kHz waveform into fixed DistilHuBERT windows. Returns (windows, tokens)."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    total = expected_tokens(len(wav))
    n = max(1, math.ceil(total / CORE_TOKENS))
    left = CTX_TOKENS * HOP
    need = left + (n - 1) * CORE_TOKENS * HOP + WIN_SAMPLES
    padded = np.zeros(need, dtype=np.float32)
    take = min(len(wav), need - left)
    padded[left:left + take] = wav[:take]
    starts = np.arange(n) * CORE_TOKENS * HOP
    windows = np.stack([padded[s:s + WIN_SAMPLES] for s in starts])
    return windows, total


def stitch_windows(outputs: np.ndarray, total_tokens: int) -> np.ndarray:
    """[n, WIN_TOKENS, D] window outputs -> [frames, 2, D] per-video-frame features."""
    dim = outputs.shape[-1]
    core = outputs[:, CTX_TOKENS:CTX_TOKENS + CORE_TOKENS].reshape(-1, dim)[:total_tokens]
    frames = core.shape[0] // 2
    return np.ascontiguousarray(core[: frames * 2].reshape(frames, 2, dim), dtype=np.float32)


def load_distilhubert(device="cpu", source: str = DISTIL_ID):
    import torch
    from transformers import HubertModel

    import torch

    model = HubertModel.from_pretrained(source, attn_implementation="eager")
    patch_gelu(model)
    model = model.to(device).eval().float()
    # self-check: our explicit, mask-free forward must equal Hugging Face's own forward
    with torch.no_grad():
        x = torch.randn(1, C_CHECK_SAMPLES, device=device)
        diff = (distil_forward(model, x) - model(x).last_hidden_state).abs().max().item()
    if diff > 1e-3:
        raise RuntimeError(f"DistilHuBERT forward mismatch ({diff}); unsupported transformers version")
    return model


C_CHECK_SAMPLES = 16000


def distil_forward(m, wav):
    """DistilHuBERT forward without the (all-zero, padding-free) attention-mask construction.

    Identical numbers to `m(wav).last_hidden_state` in eval mode, but the exported LiteRT graph
    has no mask/select ops left, so 100% of it can run in integer arithmetic.
    Works across transformers 4.x/5.x layer return conventions.
    """
    x = m.feature_extractor(wav).transpose(1, 2)
    fp = m.feature_projection(x)
    x = fp[0] if isinstance(fp, (tuple, list)) else fp
    enc = m.encoder
    x = x + enc.pos_conv_embed(x)
    x = enc.layer_norm(x)
    for layer in enc.layers:
        out = layer(x, attention_mask=None)
        x = out[0] if isinstance(out, (tuple, list)) else out
    return x


def _tanh_gelu_module():
    import torch
    import torch.nn as nn

    class TanhGELU(nn.Module):
        """GELU, tanh form, written with plain ops (converts cleanly to LiteRT int8)."""

        def forward(self, x):
            return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))

    return TanhGELU()


def patch_gelu(module):
    """Swap exact-erf GELU for the tanh approximation everywhere (max diff ~1e-3).

    The erf GELU does not lower to LiteRT. Applied for training-feature extraction
    AND export, so the features the visual model learns from are the ones it gets.
    """
    for name, child in list(module.named_children()):
        if type(child).__name__ in ("GELUActivation", "GELU"):
            setattr(module, name, _tanh_gelu_module())
        else:
            patch_gelu(child)
    return module


class DistilHubertWindow:
    """Fixed-shape wrapper: [B, WIN_SAMPLES] -> [B, WIN_TOKENS, 768]."""

    @staticmethod
    def build(hf_model):
        import torch.nn as nn

        class _W(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, wav):
                return distil_forward(self.m, wav)

        return _W(hf_model).eval()


def distil_features_torch(wav: np.ndarray, model, device="cpu", batch: int = 8) -> np.ndarray:
    import torch

    windows, total = make_windows(wav)
    outs = []
    with torch.inference_mode():
        for i in range(0, len(windows), batch):
            x = torch.from_numpy(windows[i:i + batch]).to(device)
            outs.append(distil_forward(model, x).float().cpu().numpy())
    return stitch_windows(np.concatenate(outs), total)


def read_audio_16k(path: str) -> np.ndarray:
    """Decode any audio/video file to mono 16 kHz float32 with ffmpeg (no librosa needed)."""
    import subprocess

    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype="<f4").copy()


def audio_windows(feats: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Per-frame audio context: frames [i-10, i+10) zero padded -> [len(idx), 40, D]."""
    dim = feats.shape[-1]
    padded = np.pad(feats, ((HALF_WINDOW, HALF_WINDOW), (0, 0), (0, 0)))
    w = np.asarray(idx)[:, None] + np.arange(2 * HALF_WINDOW)
    return padded[w].reshape(len(idx), 4 * HALF_WINDOW, dim)


# --------------------------------------------------------------------------- visual model
def build_visual_model(audio_dim: int = DISTIL_DIM):
    """Stock FeatherTalk visual UNet whose audio adapter accepts `audio_dim` features."""
    from model import AudioAdapter, Model

    net = Model()
    if audio_dim != AudioAdapter.input_dim:
        cls = type(f"AudioAdapter{audio_dim}", (AudioAdapter,), {"input_dim": audio_dim})
        net.audio_model = cls(hidden_dim=512)
    net.audio_feature_dim = audio_dim
    return net


def mouth_fill_rect() -> tuple[int, int, int, int]:
    """The exact rectangle FeatherTalk blacks out (y1, y2, x1, x2), read off the repo function."""
    from face_utils import mask_mouth

    img = np.full((IMAGE, IMAGE, 3), 255, np.uint8)
    mask_mouth(img, inner_size=IMAGE)
    ys, xs = np.where(img[..., 0] == 0)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def save_ckpt(path, net, optimizer=None, scaler=None, epoch=-1, extra=None):
    import torch

    payload = {
        "epoch": epoch,
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "model_config": {
            "model_type": "feathertalk",
            "image_size": IMAGE,
            "audio_mode": "hubert",
            "audio_encoder": "distilhubert",
            "audio_dim": getattr(net, "audio_feature_dim", DISTIL_DIM),
            "reparameterized": False,
        },
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    if extra:
        payload.update(extra)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)   # atomic: a crash mid-save never corrupts last.pth


def load_ckpt_model(path, device="cpu"):
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("model_config", {})
    net = build_visual_model(cfg.get("audio_dim", DISTIL_DIM))
    net.load_state_dict(ck["model"], strict=True)
    return net.to(device).eval(), ck


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
