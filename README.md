# jade-talker

Real-time, audio-driven talking head of **one specific person**. You train it once from a 3–5 min
video of the person, then any speech (TTS, voice) drives the lips. Runs on **plain CPUs** (int8
LiteRT) and on NVIDIA/Apple GPUs (PyTorch). Built on FeatherTalk (Apache-2.0), with English
DistilHuBERT audio features and a streaming runtime.

## Use

```python
import jade_talker as jt

av = jt.Talker("bundle/")                    # int8 LiteRT, CPU (auto-picks torch on a GPU if visual.pth exists)

# streaming TTS: push chunks as they arrive, get (t_seconds, BGR frame)
s = av.session(sr=24000)
for chunk in tts.stream("Hello there!"):
    for t, frame in s.push(chunk):
        show(frame)          # play the audio delayed by s.latency_s (2.0 s by default)
for t, frame in s.flush():
    show(frame)

for t, frame in av.stream(chunks, sr=24000):  # same, with audio encoding on a worker thread
    ...

frame = av.idle()                             # listening / not speaking (cached, ~free)
av.render("speech.wav", "out.mp4")            # offline -> mp4 with audio
```

`output="patch"` returns `(resource_frame_index, 144px patch, paste_rect)` instead of a full
frame, so a client that caches the loop video only has to receive tiny patches.

Options: `Talker(bundle, backend="litert"|"torch", threads=, workers=, split=, silence_db=-50,
stream_core_tokens=50, stream_right_tokens=50, reference="self"|frame_index)`;
`session(exact=True)` uses training-identical audio windows (cheapest, 4 s latency).

## Train a bundle

Use `notebooks/feathertalk_kaggle_int8_litert.ipynb` on Kaggle (2×T4), or run `training/` scripts:
`preprocess.py` → `qat_audio.py` → `litert_export.py audio` → `lite_engine.py features` →
`train_ddp.py` → `litert_export.py visual` (+ `visual_split`) → `make_bundle.py`.
Copy `last.pth` into the bundle as `visual.pth` for the GPU backend. Only use video of yourself or
of people who agreed to it.

## Speed (measured, 2-core CPU sandbox, int8, 144 px)

| | ms / frame |
|---|---|
| original notebook engine: visual + decode/paste | 12.1 + 2.7 |
| jade-talker, 1 interpreter | 13.0 + 1.0 |
| jade-talker, 1 interpreter per core (default) | **9.5 + 1.0** |
| + `split=True` encoder cache (approx., opt-in) | 7.8 + 0.9 |
| end-to-end streaming incl. audio + compositing | **54 fps** |

Default output matches the original engine within 1/255 per pixel. The tricks are listed in
SPEC.md.

## Licences
Code Apache-2.0-compatible; `jade_talker/_ft/` is vendored FeatherTalk (Apache-2.0).
DistilHuBERT: Apache-2.0. Bundles contain a person's likeness — don't publish them without consent.
