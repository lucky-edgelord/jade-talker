"""Resource ("body") frames: model inputs per frame + fast compositing of the mouth patch.

Speed tricks
* every resource frame is decoded ONCE into a uint8 memory-mapped cache (`frames.u8` next to the
  bundle, or in a temp dir) -> per frame there is no JPEG decode, only a page-cache read
* the generated 144x144 patch is resized + feather-blended into ONLY its own rectangle; the
  upstream code instead downsampled and re-upsampled the whole face box every frame (slower and
  it blurred the eyes/hair). Pixels outside the patch are untouched originals.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .core import CROP, IMAGE


def _crop152(img, bbox):
    xmin, ymin, xmax, ymax = bbox
    region = img[ymin:ymax, xmin:xmax]
    return cv2.resize(region, (CROP, CROP), interpolation=cv2.INTER_AREA)


class Resources:
    def __init__(self, bundle_dir: str, mouth_fill_rect, reference="self", cache_dir=None, feather_px=6):
        fdir = os.path.join(bundle_dir, "frames")
        meta = np.load(os.path.join(fdir, "meta.npz"))
        self.bboxes = meta["bboxes"].astype(int)
        self.n = len(self.bboxes)
        paths = [os.path.join(fdir, f"{i}.jpg") for i in range(self.n)]
        first = cv2.imread(paths[0])
        self.h, self.w = first.shape[:2]
        self.frames = self._frame_cache(paths, bundle_dir, cache_dir)

        y1, y2, x1, x2 = mouth_fill_rect
        inner = np.empty((self.n, IMAGE, IMAGE, 3), np.uint8)
        for i in range(self.n):
            inner[i] = _crop152(self.frames[i], self.bboxes[i])[4:4 + IMAGE, 4:4 + IMAGE]
        masked = inner.copy()
        masked[:, y1:y2, x1:x2] = 0
        ref = inner if reference == "self" else np.broadcast_to(inner[int(reference)], inner.shape)
        # model input per resource frame, uint8 NCHW [reference ; masked]
        self.inputs_u8 = np.ascontiguousarray(
            np.concatenate([ref.transpose(0, 3, 1, 2), masked.transpose(0, 3, 1, 2)], 1))
        self.inner = inner

        # paste geometry: patch pixel (u,v) in [0,144) maps to crop coords 4+u of a 152 crop
        self.rects = []
        for xmin, ymin, xmax, ymax in self.bboxes:
            sx, sy = (xmax - xmin) / CROP, (ymax - ymin) / CROP
            X1, Y1 = int(round(xmin + 4 * sx)), int(round(ymin + 4 * sy))
            X2, Y2 = int(round(xmin + (4 + IMAGE) * sx)), int(round(ymin + (4 + IMAGE) * sy))
            X1, Y1, X2, Y2 = max(X1, 0), max(Y1, 0), min(X2, self.w), min(Y2, self.h)
            self.rects.append((X1, Y1, X2, Y2))
        self.feather_px = feather_px
        self._alpha = {}

    # ------------------------------------------------------------------ frame cache
    def _frame_cache(self, paths, bundle_dir, cache_dir):
        key = hashlib.sha1(f"{os.path.abspath(bundle_dir)}:{len(paths)}:{os.path.getmtime(paths[-1])}".encode())
        cdir = cache_dir or os.path.join(tempfile.gettempdir(), "jade_talker_cache")
        os.makedirs(cdir, exist_ok=True)
        path = os.path.join(cdir, key.hexdigest()[:16] + f"_{len(paths)}x{self.h}x{self.w}.u8")
        shape = (len(paths), self.h, self.w, 3)
        if not os.path.exists(path):
            tmp = path + ".tmp"
            mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)

            def load(i):
                mm[i] = cv2.imread(paths[i])

            with ThreadPoolExecutor(min(8, os.cpu_count() or 2)) as ex:
                list(ex.map(load, range(len(paths))))
            mm.flush()
            del mm
            os.replace(tmp, path)
        return np.load(path, mmap_mode="r")

    # ------------------------------------------------------------------ compositing
    def _alpha_for(self, w, h):
        a = self._alpha.get((w, h))
        if a is None:
            f = max(1, self.feather_px)
            ramp_x = np.minimum(np.arange(w), np.arange(w)[::-1]) / f
            ramp_y = np.minimum(np.arange(h), np.arange(h)[::-1]) / f
            a = np.clip(np.minimum(ramp_y[:, None], ramp_x[None, :]), 0, 1).astype(np.float32)[..., None]
            self._alpha[(w, h)] = a
        return a

    def compose(self, idx: int, patch_bgr: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """Full BGR frame for resource frame `idx` with the generated patch blended in."""
        frame = np.array(self.frames[idx]) if out is None else np.copyto(out, self.frames[idx]) or out
        X1, Y1, X2, Y2 = self.rects[idx]
        w, h = X2 - X1, Y2 - Y1
        p = cv2.resize(patch_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        if self.feather_px <= 0:
            frame[Y1:Y2, X1:X2] = p
        else:
            a = self._alpha_for(w, h)
            roi = frame[Y1:Y2, X1:X2]
            cv2.convertScaleAbs(roi + a * (p.astype(np.float32) - roi), dst=roi)
        return frame
