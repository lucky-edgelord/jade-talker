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
- 2026-12-06 (end of session 1): CPU epoch of train_ddp works; visual int8 export 374/374 int8
  ops, PSNR 36 dB vs float, 13 ms/frame. Runtime verified vs notebook lite_engine: <=1 level
  (rounding) after fixing end-of-audio token trimming. Benchmarks in README (bench/parity_and_speed.py).
  Worker-pool (1 interpreter per core) = biggest CPU win (9.5 vs 13 ms). split encoder cache:
  7.8 ms but approx (extra int8 rounding) -> opt-in. Streaming smoke test: 54 fps end-to-end.
  Rust: not used — previous project measured cv2/numpy faster for this glue; compose is 1 ms.
  NOT verified (no GPU here): TorchVisual / CUDA graphs path, GPU delegate.
  NEXT ideas: narrower visual net (retrain, width 0.5) for ~3x fewer FLOPs; batch-B LiteRT export;
  lower-latency audio windows (core 25 / right 25) quality check; fixed-reference option quality;
  test on real English TTS + a real training run on Kaggle; tests/ folder (parity script -> pytest).
