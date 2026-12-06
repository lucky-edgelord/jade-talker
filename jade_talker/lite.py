"""Minimal LiteRT runner with int8 (de)quantisation helpers. Torch-free."""

from __future__ import annotations

import os

import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter, load_delegate
except ImportError:  # pragma: no cover - older wheels
    from tflite_runtime.interpreter import Interpreter, load_delegate  # type: ignore


def _order(names):
    def key(n):
        digits = "".join(c for c in n.split("args_")[-1] if c.isdigit())
        return int(digits) if digits else 0

    return sorted(names, key=key)


class LiteRunner:
    """One .tflite signature. Inputs/outputs are passed in their stored dtype (int8 for full-int
    models); use quantize()/dequantize() or the LUT helpers to convert."""

    def __init__(self, path: str, threads: int | None = None, gpu: bool = False):
        delegates = []
        if gpu:
            for lib in ("libLiteRtGpuAccelerator.so", "libtensorflowlite_gpu_delegate.so"):
                try:
                    delegates = [load_delegate(lib)]
                    break
                except (OSError, ValueError):
                    pass
        self.interp = Interpreter(model_path=path, num_threads=threads or os.cpu_count() or 1,
                                  experimental_delegates=delegates)
        self.run = self.interp.get_signature_runner()
        self.inputs = self.run.get_input_details()
        self.outputs = self.run.get_output_details()
        self.in_names = _order(self.inputs)
        self.out_names = _order(self.outputs)
        self.out_name = self.out_names[0]

    def qparams(self, name, output=False):
        d = (self.outputs if output else self.inputs)[name]
        return d["dtype"], d["quantization"]

    def quantize(self, name, x):
        dtype, (scale, zp) = self.qparams(name)
        if dtype == np.float32:
            return np.asarray(x, np.float32)
        info = np.iinfo(dtype)
        return np.clip(np.round(np.asarray(x, np.float32) / scale + zp), info.min, info.max).astype(dtype)

    def dequantize(self, y, name=None):
        dtype, (scale, zp) = self.qparams(name or self.out_name, output=True)
        if dtype == np.float32:
            return y
        return (y.astype(np.float32) - zp) * scale

    def __call__(self, *inputs):
        out = self.run(**dict(zip(self.in_names, inputs)))
        return [out[n] for n in self.out_names] if len(self.out_names) > 1 else out[self.out_name]


def requant_lut(src: LiteRunner, src_out: str, dst: LiteRunner, dst_in: str) -> np.ndarray | None:
    """int8 output of `src` -> int8 input of `dst` as a 256-entry table (None if not int8->int8)."""
    sd, (ss, sz) = src.qparams(src_out, output=True)
    dd, (ds, dz) = dst.qparams(dst_in)
    if sd != np.int8 or dd != np.int8:
        return None
    codes = np.arange(-128, 128, dtype=np.float32)
    return np.clip(np.round((codes - sz) * ss / ds + dz), -128, 127).astype(np.int8)
