"""Compare jade_talker against the notebook's lite_engine (reference) on one audio file.

python bench/parity_and_speed.py --bundle BUNDLE --audio speech.wav [--threads N]
Prints per-stage timings and max/mean pixel differences of the generated patches.
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--frames", type=int, default=200)
    a = ap.parse_args()

    import jade_talker as jt
    from jade_talker.audio_io import read_audio_16k
    from jade_talker.core import HALF_WINDOW, PingPong

    sys.path.insert(0, a.bundle)
    from lite_engine import FeatherTalkLite  # notebook reference engine shipped in the bundle

    wav = read_audio_16k(a.audio)
    ref = FeatherTalkLite(a.bundle, a.threads)
    t = time.perf_counter()
    feats = ref.features(wav)
    t_ref_audio = time.perf_counter() - t
    qf = ref.visual.quantize(ref.aud_name, feats)
    qpad = np.pad(qf, ((HALF_WINDOW, HALF_WINDOW), (0, 0), (0, 0)), constant_values=ref.aud_zero)
    walk = PingPong(ref.n_frames)
    n = min(a.frames, len(feats))
    order = [walk.next() for _ in range(n)]
    t = time.perf_counter()
    ref_p = [ref.predict(order[i], qpad[i:i + 2 * HALF_WINDOW].reshape(4 * HALF_WINDOW, -1)) for i in range(n)]
    t_ref = (time.perf_counter() - t) / n * 1e3
    import cv2

    img = cv2.imread(ref.frame_paths[order[0]])
    t = time.perf_counter()
    for i in range(20):
        ref._paste(cv2.imread(ref.frame_paths[order[i]]), order[i], ref_p[i])
    t_ref_paste = (time.perf_counter() - t) / 20 * 1e3

    print(f"reference  audio {t_ref_audio * 1e3:.0f} ms total | visual {t_ref:.2f} ms/frame | "
          f"decode+paste {t_ref_paste:.2f} ms/frame")

    for label, kw in [("1 worker x all threads", dict(workers=1)), ("1 worker/core (default)", {}),
                      ("workers + split cache", dict(split=True))]:
        tk = jt.Talker(a.bundle, backend="litert", threads=a.threads, silence_db=None, **kw)
        if kw.get("split"):
            t = time.perf_counter()
            tk.visual.precompute(range(tk.res.n))
            print(f"           encoder cache for {tk.res.n} frames: {(time.perf_counter() - t) * 1e3:.0f} ms (once)")
        s = tk.session(exact=True, output="patch")
        t = time.perf_counter()
        s._ingest(wav)
        s._ingest_flush()
        t_audio = time.perf_counter() - t
        t = time.perf_counter()
        out = s._emit(final=True)[:n]
        t_vis = (time.perf_counter() - t) / len(out) * 1e3
        patches = [p for _, (i, p, r) in out]
        d = np.abs(np.stack(patches).astype(int) - np.stack(ref_p).astype(int))
        t = time.perf_counter()
        for k in range(20):
            tk.res.compose(out[k][1][0], patches[k])
        t_comp = (time.perf_counter() - t) / 20 * 1e3
        bad = np.where(d.reshape(len(d), -1).max(1) > 1)[0]
        print("           frames with diff>1:", bad[:10], "of", len(d))
        print(f"{label:24s} audio {t_audio * 1e3:.0f} ms total | visual {t_vis:.2f} ms/frame | compose {t_comp:.2f} ms/frame"
              f" | patch diff vs reference max {d.max()} mean {d.mean():.3f}")


if __name__ == "__main__":
    main()
