"""Visual backends: per resource frame + 40-token audio window -> 144x144 BGR uint8 patch.

LiteVisual  : int8 LiteRT (CPU/XNNPACK, or GPU delegate). With a split bundle
              (visual_encoder_int8 + visual_decoder_int8) the encoder output of every resource
              frame is computed once and cached (int8), so per frame only the decoder runs.
TorchVisual : PyTorch on CUDA / MPS / CPU from the training checkpoint. fp16, encoder outputs of
              all resource frames resident on the device, batched decode, optional CUDA graphs.
Both expose predict(idx_list, audio_windows) -> (B,144,144,3) uint8 BGR.
"""

from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np

from .core import IMAGE
from .lite import LiteRunner


class LiteVisual:
    backend = "litert"

    def __init__(self, bundle_dir, cfg, resources, threads=None, gpu=False, cache_mb=512, workers=None,
                 split=False):
        """workers: number of interpreters rendering different frames in parallel (default: one per
        core, 1 thread each — measured 1.35x the throughput of one 2-thread interpreter on 2 cores).
        split: cache the encoder output per resource frame (~17% faster on CPU, but adds one extra
        int8 rounding: mean ~1.5 / max ~24 levels vs the single model). Exact on the torch backend."""
        from concurrent.futures import ThreadPoolExecutor

        self.res = resources
        threads = threads or os.cpu_count() or 1
        self.workers = max(1, workers or threads)
        per = max(1, threads // self.workers)
        self.split = split and "visual_decoder" in cfg
        if self.split:
            self.enc = LiteRunner(os.path.join(bundle_dir, cfg["visual_encoder"]), threads, gpu)
            self.decs = [LiteRunner(os.path.join(bundle_dir, cfg["visual_decoder"]), per, gpu)
                         for _ in range(self.workers)]
            self.dec = self.decs[0]
            img_name = self.enc.in_names[0]
            self.aud_name = self.dec.in_names[-1]
            self.feat_names = self.dec.in_names[:-1]
            self.out = self.dec
            per_b = sum(int(np.prod(v.shape)) * v.dtype.itemsize for v in self.enc(
                self.enc.quantize(img_name, np.zeros((1, 6, IMAGE, IMAGE), np.float32))))
            self.cache_frames = max(1, int(cache_mb * 2**20 // per_b))
            # encoder int8 outputs -> decoder int8 inputs (different calibrated scales): LUT per tensor
            from .lite import requant_lut

            self.feat_luts = [requant_lut(self.enc, self.enc.out_names[k], self.dec, self.dec.in_names[k])
                              for k in range(len(self.feat_names))]
            self.cache: OrderedDict = OrderedDict()
            src = self.enc
        else:
            self.nets = [LiteRunner(os.path.join(bundle_dir, cfg["visual_model"]), per, gpu)
                         for _ in range(self.workers)]
            self.net = self.nets[0]
            img_name, self.aud_name = self.net.in_names
            self.out = self.net
            src = self.net
        self.pool = ThreadPoolExecutor(self.workers) if self.workers > 1 else None
        # uint8 pixel -> model input code, as a 256-entry table; inputs pre-quantised per frame
        lut = src.quantize(img_name, np.arange(256, dtype=np.float32) / 255.0)
        self.inputs_q = lut[resources.inputs_u8]
        self.aud_dtype, _ = self.out.qparams(self.aud_name)
        odt, _ = self.out.qparams(self.out.out_name, output=True)
        if odt != np.float32:
            info = np.iinfo(odt)
            codes = np.arange(info.min, info.max + 1)
            self.out_lut = np.clip(np.round(self.out.dequantize(codes.astype(odt)) * 255), 0, 255).astype(np.uint8)
            self.out_off = -int(info.min)
        else:
            self.out_lut = None

    def quantize_audio(self, feats_float):
        return self.out.quantize(self.aud_name, feats_float)

    def _encode(self, idx):
        hit = self.cache.get(idx)
        if hit is not None:
            self.cache.move_to_end(idx)
            return hit
        feats = self.enc(self.inputs_q[idx][None])
        feats = feats if isinstance(feats, list) else [feats]
        feats = [lut[f.astype(np.int16) + 128] if lut is not None else np.array(f)
                 for f, lut in zip(feats, self.feat_luts)]  # requantise + detach from interpreter buffers
        self.cache[idx] = feats
        if len(self.cache) > self.cache_frames:
            self.cache.popitem(last=False)
        return feats

    def precompute(self, indices):
        if self.split:
            for i in indices:
                if len(self.cache) >= self.cache_frames:
                    break
                self._encode(int(i))

    def _to_u8(self, y):
        if self.out_lut is not None:
            u8 = self.out_lut[y.astype(np.int32) + self.out_off]
        else:
            u8 = np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)
        return u8.transpose(0, 2, 3, 1)

    def predict(self, idx_list, aud_q):
        """aud_q: (B,40,768) already in the visual model's audio input dtype."""
        idx_list = [int(i) for i in idx_list]
        if self.split:  # encoder cache filled serially (cheap, shared)
            feats = [self._encode(i) for i in idx_list]
        runners = self.decs if self.split else self.nets

        def run(w, ks):
            r = runners[w]
            if self.split:
                return [np.array(r(*feats[k], aud_q[k][None])) for k in ks]
            return [np.array(r(self.inputs_q[idx_list[k]][None], aud_q[k][None])) for k in ks]

        n = len(idx_list)
        if self.pool is None or n == 1:
            ys = run(0, range(n))
        else:
            parts = [list(range(w, n, self.workers)) for w in range(self.workers)]
            res = list(self.pool.map(run, range(self.workers), parts))
            ys = [None] * n
            for ks, outs in zip(parts, res):
                for k, y in zip(ks, outs):
                    ys[k] = y
        return self._to_u8(np.concatenate(ys))


class TorchVisual:
    backend = "torch"

    def __init__(self, ckpt_path, resources, device=None, half=None, cuda_graphs=True, max_batch=8):
        import torch

        from ._ft.model import AudioAdapter, Model

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        self.dev = torch.device(device)
        half = (self.dev.type != "cpu") if half is None else half
        self.dtype = torch.float16 if half else torch.float32
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck)
        dim = ck.get("model_config", {}).get("audio_dim", 768)
        net = Model()
        if dim != AudioAdapter.input_dim:
            net.audio_model = type(f"AudioAdapter{dim}", (AudioAdapter,), {"input_dim": dim})(hidden_dim=512)
        net.load_state_dict(sd, strict=True)
        self.net = net.to(self.dev, self.dtype).eval()
        if self.dev.type == "cuda":
            torch.backends.cudnn.benchmark = True
            self.net = self.net.to(memory_format=torch.channels_last)
        self.res = resources
        # ---- exact trick: encoder outputs of every resource frame, resident on the device
        with torch.inference_mode():
            x = torch.from_numpy(resources.inputs_u8)
            encs = []
            for s in range(0, len(x), 32):
                xb = x[s:s + 32].to(self.dev).to(self.dtype) / 255.0
                encs.append(self.net.encode_image(xb))
            self.enc = [torch.cat([e[k] for e in encs]) for k in range(5)]
        self.max_batch = max_batch
        self.graphs = {}
        self.use_graphs = cuda_graphs and self.dev.type == "cuda"

    def quantize_audio(self, feats_float):
        return feats_float  # float features straight through

    def _decode(self, idx_t, aud):
        return self.net.decode_features(*[e[idx_t] for e in self.enc], aud)

    def _graph_decode(self, idx_t, aud):
        torch = self.torch
        b = idx_t.shape[0]
        g = self.graphs.get(b)
        if g is None:
            si, sa = idx_t.clone(), aud.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._decode(si, sa)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                so = self._decode(si, sa)
            g = self.graphs[b] = (graph, si, sa, so)
        graph, si, sa, so = g
        si.copy_(idx_t)
        sa.copy_(aud)
        graph.replay()
        return so

    def predict(self, idx_list, aud):
        torch = self.torch
        out = []
        with torch.inference_mode():
            for s in range(0, len(idx_list), self.max_batch):
                ii = torch.as_tensor(np.asarray(idx_list[s:s + self.max_batch]), device=self.dev, dtype=torch.long)
                a = torch.as_tensor(np.asarray(aud[s:s + self.max_batch], np.float32)).to(self.dev, self.dtype)
                y = self._graph_decode(ii, a) if self.use_graphs else self._decode(ii, a)
                # uint8 conversion on the device -> 4x less PCIe traffic
                out.append((y.float().clamp_(0, 1).mul_(255).round_().to(torch.uint8)
                            .permute(0, 2, 3, 1).contiguous().cpu().numpy()))
        return np.concatenate(out)
