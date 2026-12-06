"""Assemble the downloadable, torch-free, int8 LiteRT bundle (+ zip)."""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

README = """# FeatherTalk — int8 LiteRT talking head ({name})

Pure int8 (weights and activations) LiteRT models, CPU only. No PyTorch, no GPU.

| file | what |
|---|---|
| `audio_int8.tflite` | DistilHuBERT (English), quantization-aware fine-tuned, 5 s windows |
| `visual_int8.tflite` | your personalised FeatherTalk 144x144 face model |
| `frames/` | {frames} reference video frames + face boxes (the "body" that gets animated) |
| `lite_engine.py` | Python API + CLI |
| `server.py` | HTTP API (FastAPI) |

## Install
```bash
pip install -r requirements.txt        # plus the ffmpeg binary (apt install ffmpeg / brew install ffmpeg)
```

## Command line
```bash
python lite_engine.py render --audio speech.wav --out talk.mp4
```

## Python
```python
from lite_engine import FeatherTalkLite
eng = FeatherTalkLite(".")                  # load once
stats = eng.render("speech.wav", "talk.mp4")
print(stats)                                # realtime_factor > 1 means faster than real time
```

## HTTP
```bash
pip install fastapi uvicorn python-multipart
python server.py --port 8000                # docs at http://localhost:8000/docs
curl -F "audio=@speech.wav" http://localhost:8000/speak -o talk.mp4
```

Any audio ffmpeg can read works (wav, mp3, m4a, even a video file). Output is 25 fps H.264 + AAC.
Quality reports from training: `reports/`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--litert", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="person")
    ap.add_argument("--resource_seconds", type=float, default=30)
    ap.add_argument("--resource_start", type=float, default=0)
    ap.add_argument("--zip", default="")
    a = ap.parse_args()

    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    os.makedirs(os.path.join(a.out, "frames"))
    os.makedirs(os.path.join(a.out, "reports"))
    cache = np.load(os.path.join(a.data, "cache.npz"))
    n = len(cache["bboxes"])
    s = int(a.resource_start * 25)
    e = min(n, s + int(a.resource_seconds * 25))
    s = max(0, min(s, e - 2))
    for j, i in enumerate(range(s, e)):
        shutil.copy(os.path.join(a.data, "full_body_img", f"{i}.jpg"), os.path.join(a.out, "frames", f"{j}.jpg"))
    np.savez(os.path.join(a.out, "frames", "meta.npz"), bboxes=cache["bboxes"][s:e])
    prep = json.load(open(os.path.join(a.data, "prep_report.json")))
    cfg = {"name": a.name, "audio_model": "audio_int8.tflite", "visual_model": "visual_int8.tflite",
           "mouth_fill_rect": prep["mouth_fill_rect"], "fps": 25, "image_size": 144,
           "audio_encoder": "ntu-spml/distilhubert (QAT int8)", "resource_frames": e - s}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    for f in ("audio_int8.tflite", "visual_int8.tflite"):
        shutil.copy(os.path.join(a.litert, f), a.out)
    for f in ("audio_report.json", "visual_report.json"):
        if os.path.exists(os.path.join(a.litert, f)):
            shutil.copy(os.path.join(a.litert, f), os.path.join(a.out, "reports"))
    for f in ("lite_engine.py", "ft_core.py", "server.py"):
        shutil.copy(os.path.join(HERE, f), a.out)
    with open(os.path.join(a.out, "requirements.txt"), "w") as fh:
        fh.write("ai-edge-litert>=2.0\nnumpy\nopencv-python-headless\n# HTTP API only:\nfastapi\nuvicorn\npython-multipart\n")
    with open(os.path.join(a.out, "README.md"), "w") as fh:
        fh.write(README.format(name=a.name, frames=e - s))
    if a.zip:
        base = a.zip[:-4] if a.zip.endswith(".zip") else a.zip
        shutil.make_archive(base, "zip", os.path.dirname(os.path.abspath(a.out)), os.path.basename(a.out))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(a.out) for f in fs)
    print(json.dumps({"bundle": a.out, "resource_frames": e - s, "size_mb": round(size / 2**20, 1),
                      "zip": a.zip or None}))


if __name__ == "__main__":
    main()
