"""Constants + audio windowing shared by training and runtime (numpy only, torch-free).

Must stay numerically identical to training/ft_core.py (the training features are produced
by the int8 audio model through these exact windows)."""

from __future__ import annotations

import math

import numpy as np

SR = 16000          # audio sample rate
HOP = 320           # 20 ms per audio token
KERNEL = 400        # HuBERT conv receptive field
FPS = 25            # video fps -> 2 audio tokens per frame
HALF_WINDOW = 10    # +-10 frames of audio context -> 40 tokens per frame
WIN_TOKENS = 250    # DistilHuBERT runs on fixed 5 s windows (static shape)
CTX_TOKENS = 50     # training: 1 s context each side ...
CORE_TOKENS = WIN_TOKENS - 2 * CTX_TOKENS  # ... 3 s kept per window
WIN_SAMPLES = (WIN_TOKENS - 1) * HOP + KERNEL  # 80,080
IMAGE = 144
CROP = 152


def expected_tokens(num_samples: int) -> int:
    return max(0, (num_samples - (KERNEL - HOP)) // HOP)


def make_windows(wav: np.ndarray):
    """Offline windows exactly as training (core 3 s, context 1 s)."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    total = expected_tokens(len(wav))
    n = max(1, math.ceil(total / CORE_TOKENS))
    left = CTX_TOKENS * HOP
    need = left + (n - 1) * CORE_TOKENS * HOP + WIN_SAMPLES
    padded = np.zeros(need, dtype=np.float32)
    take = min(len(wav), need - left)
    padded[left:left + take] = wav[:take]
    starts = np.arange(n) * CORE_TOKENS * HOP
    return np.stack([padded[s:s + WIN_SAMPLES] for s in starts]), total


def stitch_windows(outputs: np.ndarray, total_tokens: int) -> np.ndarray:
    dim = outputs.shape[-1]
    core = outputs[:, CTX_TOKENS:CTX_TOKENS + CORE_TOKENS].reshape(-1, dim)[:total_tokens]
    frames = core.shape[0] // 2
    return np.ascontiguousarray(core[: frames * 2].reshape(frames, 2, dim), dtype=np.float32)


class StreamWindower:
    """Incremental version of make_windows with a configurable core/right-context split.

    Every window is still WIN_TOKENS long (same static model input). Window k emits tokens
    [k*core, (k+1)*core) and sees `right` tokens of future audio, so a token becomes available
    once audio up to (its time + right*20 ms) has arrived.

      core=150, right=50  -> identical to training/offline (latency up to 4 s, cheapest)
      core=50,  right=50  -> default streaming: <=2 s look-ahead, 3x the audio-model cost
      core=25,  right=25  -> low latency (<=1 s), more train/test feature shift
    """

    def __init__(self, core: int = 50, right: int = 50):
        assert core % 2 == 0 and core + right <= WIN_TOKENS
        self.core, self.right = core, right
        self.left = WIN_TOKENS - core - right
        self.buf = np.zeros(self.left * HOP, np.float32)  # left zero padding, like training
        self.base = 0  # padded-sample index of buf[0]
        self.k = 0     # next window index
        self.n_in = 0  # real samples received

    def _window_start(self, k):
        return k * self.core * HOP

    def push(self, wav16k: np.ndarray):
        """-> list of (first_token_index, window[WIN_SAMPLES]) ready to run."""
        x = np.asarray(wav16k, np.float32).reshape(-1)
        self.buf = np.concatenate([self.buf, x])
        self.n_in += len(x)
        out = []
        while True:
            s = self._window_start(self.k)
            if s + WIN_SAMPLES > self.base + len(self.buf):
                break
            out.append((self.k * self.core, self.buf[s - self.base: s - self.base + WIN_SAMPLES].copy()))
            self.k += 1
        drop = self._window_start(self.k) - self.base
        if drop > 0:
            self.buf = self.buf[drop:]
            self.base += drop
        return out

    def flush(self):
        """Zero-pad the tail; returns remaining windows and the total token count."""
        total = expected_tokens(self.n_in)
        out = []
        while self.k * self.core < total:
            s = self._window_start(self.k)
            need = s + WIN_SAMPLES - (self.base + len(self.buf))
            if need > 0:
                self.buf = np.concatenate([self.buf, np.zeros(need, np.float32)])
            out.append((self.k * self.core, self.buf[s - self.base: s - self.base + WIN_SAMPLES].copy()))
            self.k += 1
        return out, total

    def core_slice(self):
        return slice(self.left, self.left + self.core)


class PingPong:
    """Resource-frame walk (forward, then backward) — same as FeatherTalk's inference."""

    def __init__(self, n, start=0):
        self.n, self.index, self.step = n, start, 0

    def next(self):
        if self.n == 1:
            return 0
        if self.index >= self.n - 1:
            self.step = -1
        if self.index <= 0:
            self.step = 1
        self.index += self.step
        return self.index
