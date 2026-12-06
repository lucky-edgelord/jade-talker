# AGENTS.md — jade-talker

Read SPEC.md first. Rules:
- Upstream FeatherTalk is cloned (not vendored) at pinned commit 7a8bb04 by training scripts.
  Its model.py is the reference for the visual net; keep checkpoints loadable by it.
- Every speed trick must be verified against the plain path (max abs pixel diff reported in tests).
- Rust/GPU kernels only where bench/ shows a win; pure-Python/numpy fallback must always work.
- Never commit weights, videos or bundles (personal likeness + size). .gitignore covers them.
- Only build talking heads of people who consented (the user / licensed actors).

## Environment used to build (Linux sandbox, CPU only, 2 cores)
torch 2.14 CPU, litert-torch 0.10, ai-edge-litert 2.3, litert-quantizer 0.11, transformers.
Test clip: FeatherTalk's demo video, left half (Chinese news anchor), 60 s @25 fps.

## Progress log (append, newest last)
- 2026-12-06: Context — previous attempt (MobilePortrait -> PyTorch/LiteRT, in
  lucky-edgelord/mobileportrait-mlx working copy) abandoned for speed: 240 GFLOP/frame, no weights.
  Lessons kept: LiteRT export needs no torch.arange/eye in graph (STABLEHLO_IOTA unsupported);
  Rust image glue was SLOWER than cv2/numpy at 256px (rayon overhead) — measure before using Rust.
- 2026-12-06: Notebook bug #1 fixed: preprocess.load_landmarker used a relative repo path then
  chdir'd -> ModuleNotFoundError (abspath now). Preprocess on CPU: 7.8 fps (fine; GPU on Kaggle).
- 2026-12-06: Pipeline smoke-tested on CPU (demo clip): preprocess OK (after fix #1), QAT OK,
  audio int8 export OK (228/228 int8 ops, 23 MB, 183 ms per 5 s window on 2 cores = ~6% realtime
  in offline/exact mode), features OK. Visual net: 5.2M params, 2.2 GFLOP/frame, torch fp32 1-thread
  67 ms (encoder 13.5 ms = cacheable exactly; decoder 48 ms).
- Runtime package jade_talker/ written: core (StreamWindower), audio_io, lite (LUT requant),
  frames (mmap frame cache, patch-only feather composite), visual (LiteVisual full/split with
  int8 encoder cache, TorchVisual fp16 + device-resident encoder cache + CUDA graphs),
  talker (Talker/Session: streaming, silence cache, idle(), render()).
  training/litert_export.py gained `visual_split` (encoder/decoder int8 models).
  NOT yet verified: split export, runtime parity vs training/lite_engine.py, benchmarks.
