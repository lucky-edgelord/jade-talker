"""Video -> frames + landmarks + an in-memory training cache (one pass, GPU landmarks).

Original FeatherTalk re-decodes JPEGs and re-crops every sample, every epoch, on the CPU.
Here every frame is cropped ONCE into a uint8 cache (N x 144 x 144 x 3), which the trainer
keeps entirely on the GPU, so the data loader disappears from the critical path.

  python preprocess.py --video train_25fps.mp4 --repo FeatherTalk --out data/person
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_core as C  # noqa: E402


def load_landmarker(repo):
    du = os.path.abspath(os.path.join(repo, "data_utils"))
    sys.path.insert(0, du)
    cwd = os.getcwd()
    os.chdir(du)                       # the repo loads its model files by relative path
    try:
        from get_landmark import Landmark, face_det
        lm = Landmark()
    finally:
        os.chdir(cwd)
    return lm, face_det


@torch.no_grad()
def detect(lm, face_det, img):
    """Same maths as data_utils/get_landmark.py, but on an in-memory image. None if no face."""
    crops, boxes, _, _ = face_det(img, lm.det_net)
    if not crops:
        return None
    cropped = crops[0]
    h, w = cropped.shape[:2]
    x1, y1 = boxes[0][:2]
    inp = cv2.resize(cropped, (192, 192)).astype(np.float32) / 255.0
    inp = torch.from_numpy(inp.transpose(2, 0, 1))[None].to(lm.device)
    pts = lm.pfld_backbone(inp)[0].cpu().numpy() + lm.mean_face
    pts = pts.reshape(-1, 2)
    pts[:, 0] *= w
    pts[:, 1] *= h
    pts = pts.astype(np.int32)
    pts[:, 0] += x1
    pts[:, 1] += y1
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jpeg_quality", type=int, default=95)
    a = ap.parse_args()
    C.add_repo(a.repo)
    from dataset_mouth_roi import MouthRoiConfig, mouth_roi_from_landmarks
    from face_utils import compute_face_bbox

    os.makedirs(os.path.join(a.out, "full_body_img"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "landmarks"), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.video, "-vn", "-ac", "1", "-ar", "16000",
                    os.path.join(a.out, "aud.wav")], check=True)

    cap = cv2.VideoCapture(a.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if abs(fps - C.FPS) > 0.01:
        raise SystemExit(f"video must be 25 fps (got {fps}); the ingest step should have fixed this")
    lm, face_det = load_landmarker(a.repo)
    mcfg = MouthRoiConfig()
    inner, bboxes, rois = [], [], []
    misses, last_pts, i = 0, None, 0
    pool = ThreadPoolExecutor(4)
    writes = []
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])[1]
        writes.append(pool.submit(buf.tofile, os.path.join(a.out, "full_body_img", f"{i}.jpg")))
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)         # train on exactly what inference will read
        pts = detect(lm, face_det, img)
        if pts is None:
            misses += 1
            if last_pts is None:
                raise SystemExit(f"no face found in frame {i}: the very first frames need a visible face")
            pts = last_pts
        last_pts = pts
        with open(os.path.join(a.out, "landmarks", f"{i}.lms"), "w") as f:
            f.write("\n".join(f"{p[0]} {p[1]}" for p in pts) + "\n")
        H, W = img.shape[:2]
        xmin, ymin, xmax, ymax = compute_face_bbox(pts)
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(W, xmax), min(H, ymax)
        crop = cv2.resize(img[ymin:ymax, xmin:xmax], (C.CROP, C.CROP), interpolation=cv2.INTER_AREA)
        inner.append(crop[4:4 + C.IMAGE, 4:4 + C.IMAGE])
        bboxes.append((xmin, ymin, xmax, ymax))
        rois.append(mouth_roi_from_landmarks(pts, mcfg, image_size=C.IMAGE))
        i += 1
        if i % 250 == 0 or i == total:
            el = time.time() - t0
            print(f"[prep] {i}/{total} frames  {i / el:.1f} fps  eta {(total - i) / max(i / el, 1e-6) / 60:.1f} min  "
                  f"(no-face frames so far: {misses})", flush=True)
    cap.release()
    for w in writes:
        w.result()
    np.savez(os.path.join(a.out, "cache.npz"), inner=np.stack(inner), bboxes=np.array(bboxes, np.int32),
             rois=np.array(rois, np.int32))
    C.write_json(os.path.join(a.out, "prep_report.json"),
                 {"frames": i, "no_face_frames": misses, "height": int(img.shape[0]), "width": int(img.shape[1]),
                  "seconds": round(time.time() - t0, 1), "mouth_fill_rect": C.mouth_fill_rect()})
    print(f"[prep] done: {i} frames, {misses} without a detected face ({100 * misses / max(i, 1):.1f}%)")
    if misses > 0.05 * i:
        print("[prep] WARNING: >5% of frames had no face. Use a steadier, face-forward video for best results.")


if __name__ == "__main__":
    main()
