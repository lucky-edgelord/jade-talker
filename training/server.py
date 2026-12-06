"""Tiny HTTP API around the int8 LiteRT engine.

    pip install -r requirements.txt
    python server.py --port 8000            # then open http://localhost:8000/docs

    curl -F "audio=@speech.wav" http://localhost:8000/speak -o talk.mp4
"""
from __future__ import annotations

import argparse
import os
import tempfile
import threading
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from lite_engine import FeatherTalkLite

HERE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="FeatherTalk int8 LiteRT API", version="1.0")
_engine: FeatherTalkLite | None = None
_lock = threading.Lock()          # one render at a time: each render already uses every core


def engine() -> FeatherTalkLite:
    global _engine
    if _engine is None:
        _engine = FeatherTalkLite(os.environ.get("FEATHERTALK_BUNDLE", HERE),
                                  int(os.environ.get("FEATHERTALK_THREADS", "0")) or None)
    return _engine


@app.get("/health")
def health():
    e = engine()
    return {"ok": True, "resource_frames": e.n_frames, "size": [e.width, e.height], "threads": e.threads,
            "audio_model": e.cfg["audio_model"], "visual_model": e.cfg["visual_model"]}


@app.post("/speak")
def speak(audio: UploadFile = File(..., description="speech: wav/mp3/m4a/anything ffmpeg reads")):
    suffix = os.path.splitext(audio.filename or "")[1] or ".wav"
    src = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    src.write(audio.file.read())
    src.close()
    out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    try:
        with _lock:
            t = time.time()
            stats = engine().render(src.name, out)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"render failed: {exc}") from exc
    finally:
        os.remove(src.name)
    headers = {"X-Render-Seconds": f"{time.time() - t:.2f}", "X-Realtime-Factor": str(stats["realtime_factor"])}
    return FileResponse(out, media_type="video/mp4", filename="feathertalk.mp4", headers=headers,
                        background=BackgroundTask(os.remove, out))


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    engine()   # load models before the first request
    uvicorn.run(app, host=a.host, port=a.port)
