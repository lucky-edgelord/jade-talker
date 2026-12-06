# jade-talker — SPEC

Real-time, audio-driven talking head of ONE specific person, as an importable Python module.

```python
import jade_talker as jt
av = jt.Talker("bundle/")                  # trained per-person bundle (models + loop video frames)
for t, frame in av.stream(tts_chunks, sr=24000):   # streaming TTS / voice in
    show(frame)                             # BGR full frame (or av.patch mode: 144px mouth patch + frame index)
av.render("speech.wav", "out.mp4")          # offline
```

## Why this architecture (decided 2026-12-06)
- One-shot photo models (MobilePortrait/LivePortrait/Ditto) re-render the WHOLE head every frame
  (MobilePortrait measured: ~240 GFLOP/frame) -> GPU-only.
- Wav2Lip/MuseTalk: user found too slow.
- **FeatherTalk** (github.com/anliyuan/FeatherTalk, Apache-2.0, pinned commit 7a8bb04): per-person
  model trained on a 3-5 min video; renders only a 144x144 face patch (~5.5M params) pasted onto
  a looping reference video. Head motion/blinks come free from the real footage.
- Audio: English DistilHuBERT (ntu-spml/distilhubert, 768-d, 20 ms tokens) made int8-safe by QAT
  (FeatherTalk's bundled FeatherHuBERT is Chinese-only).
- Origin: user's Kaggle notebook `feathertalk_kaggle_int8_litert.ipynb` (2xT4 training -> int8 LiteRT).
  Its scripts were extracted into `training/` and fixed (see AGENTS.md log).

## Layout
```
jade_talker/            runtime package (torch-free on CPU path)
  core.py               audio windowing/stitching + constants shared with training (was ft_core.py)
  engine.py             LiteRT / torch backends, cached encoder, batching, silence skip
  stream.py             streaming TTS -> frames, A/V timestamps
  composite.py          patch -> full frame (numpy/cv2; Rust ext if faster)
training/               GPU training pipeline (from the notebook): preprocess, qat_audio, train_ddp,
                        litert_export, make_bundle
rust/                   optional PyO3 kernels (only kept where benchmarks show a win)
notebooks/              fixed Kaggle notebook
bench/                  per-stage benchmarks
```

## Speed plan ("dirty tricks"), in order of payoff
1. Cache the visual ENCODER output for the loop frames (input = masked loop frame + reference
   frame; audio enters only in the decoder) -> per frame only the decoder runs. (verify exactness)
2. Silence skip: frames whose audio window is silent show the original loop frame (no network).
3. Batch N frames per invoke (LiteRT/TensorRT) for throughput; stream with small chunks.
4. int8 XNNPACK on CPU; fp16 TensorRT / torch.compile+CUDA graphs on NVIDIA; Core ML on Apple.
5. Patch-only output mode: client caches the loop video, server sends 144px patches + frame idx.
6. Audio encoder amortised over chunks; streaming window sized for latency.
