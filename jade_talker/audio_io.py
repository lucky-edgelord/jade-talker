"""Audio I/O: chunk-continuous resampling (for streaming TTS), ffmpeg decode, wav write."""

from __future__ import annotations

import subprocess

import numpy as np

from .core import SR


def to_float(x) -> np.ndarray:
    """int16 / int32 / float PCM (any shape) -> float32 mono in [-1, 1]."""
    x = np.asarray(x)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=int(np.argmin(x.shape)))
    return x


def read_audio_16k(path: str) -> np.ndarray:
    """Any audio/video file -> mono 16 kHz float32 (ffmpeg, same as training)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").copy()


class StreamResampler:
    """Chunk-continuous resampler (windowed-sinc anti-alias + linear interp, carried state).
    Used for BOTH training data prep and runtime so features match exactly."""

    def __init__(self, sr_in: int, sr_out: int = SR, taps: int = 63):
        self.r = sr_in / sr_out
        self.pos = 0.0  # fractional read position (input samples) of next output sample
        self.buf = np.zeros(0, np.float32)
        self.base = 0  # absolute input index of buf[0]
        if self.r > 1.0:  # downsampling: low-pass at 0.45 * sr_out
            fc = 0.45 / self.r
            n = np.arange(taps) - (taps - 1) / 2
            h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(taps)
            self.h = (h / h.sum()).astype(np.float32)
        else:
            self.h = None
        self.tail = np.zeros(0 if self.h is None else taps - 1, np.float32)
        self.delay = 0 if self.h is None else (taps - 1) / 2
        self.pos = float(self.delay)  # compensate the FIR group delay

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = to_float(x)
        if self.r == 1.0:
            return x
        if self.h is not None:
            z = np.concatenate([self.tail, x])
            y = np.convolve(z, self.h, mode="valid").astype(np.float32)
            self.tail = z[len(z) - (len(self.h) - 1):]
        else:
            y = x
        self.buf = np.concatenate([self.buf, y])
        last = self.base + len(self.buf) - 1  # last available filtered sample (absolute)
        if self.pos > last - 1:
            return np.zeros(0, np.float32)
        n = int((last - 1 - self.pos) // self.r) + 1
        p = self.pos + self.r * np.arange(n)
        out = np.interp(p - self.base, np.arange(len(self.buf)), self.buf).astype(np.float32)
        self.pos = float(p[-1] + self.r)
        drop = int(np.floor(self.pos)) - self.base - 1
        if drop > 0:
            self.buf = self.buf[drop:]
            self.base += drop
        return out

    def flush(self) -> np.ndarray:
        if self.h is None:
            return np.zeros(0, np.float32)
        return self(np.zeros(len(self.h), np.float32))


def to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Whole-signal conversion with the same resampler the streaming path uses."""
    if sr == SR:
        return to_float(wav) if np.asarray(wav).ndim == 1 else resample(to_float(wav), SR, SR)
    r = StreamResampler(sr)
    n = int(round(len(wav) * SR / sr))
    return np.concatenate([r(wav), r.flush()])[:n]


def write_wav(path, x, sr):
    import wave

    if x.ndim > 1:
        x = x.mean(axis=int(np.argmin(x.shape)))
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())
