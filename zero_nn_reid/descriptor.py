"""63-D Core-Crop 3-Zone HSV-6V Hellinger + CIE Lab Descriptor & Depth-Consistent BoxGeometry.

Zero neural weights (0 KB). Designed for real-time edge CPU and MCU deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class BoxGeometry:
    """Normalized pedestrian bounding-box geometry for depth-consistent matching."""

    height: float
    width: float
    aspect: float
    y2: float
    cx: float
    border_clear: bool


def box_geometry(box_xyxy: np.ndarray, img_w: int, img_h: int, border_margin_px: float = 8.0) -> BoxGeometry:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    border_clear = (
        x1 >= border_margin_px
        and y1 >= border_margin_px
        and (img_w - x2) >= border_margin_px
        and (img_h - y2) >= border_margin_px
    )
    return BoxGeometry(
        height=bh,
        width=bw,
        aspect=bw / bh,
        y2=y2,
        cx=0.5 * (x1 + x2),
        border_clear=border_clear,
    )


def geometry_similarity(a: BoxGeometry, b: BoxGeometry) -> tuple[float, bool]:
    """Depth-consistent height & aspect similarity in [0, 1] matching evaluated Python implementation."""
    if not (a.border_clear and b.border_clear):
        return 1.0, False
    scale = max(a.height, b.height, 1.0)
    if abs(a.y2 - b.y2) > 0.35 * scale:
        return 1.0, False
    h_log_diff = abs(math.log(max(b.height, 1.0) / max(a.height, 1.0)))
    a_log_diff = abs(math.log(max(b.aspect, 0.05) / max(a.aspect, 0.05)))
    height_sim = math.exp(-h_log_diff / 0.35)
    aspect_sim = math.exp(-a_log_diff / 0.55)
    return float(0.75 * height_sim + 0.25 * aspect_sim), True


class FastZoneColorLabExtractor:
    """Single-resize, single-convert 63-D Zero-NN HSV-6V Hellinger + CIE Lab descriptor.

    Crops the interior core torso/legs region [0.16..0.84 H, 0.24..0.76 W] ONCE, resizes to
    12x34 (408 pixels), and computes 3 anatomical zone histograms (12 chromatic Hue bins +
    6 achromatic Value bins, Hellinger square-root embedded) concatenated with 9 CIE Lab
    zone chromaticity/luminance means under fixed [0.84, 0.16] L2-normalized weighting.
    """

    HUE_BINS = 12
    ACHROM_BINS = 6
    SAT_THRESH = 38
    VAL_THRESH = 34
    HIST_WEIGHT = 0.84
    LAB_WEIGHT = 0.16
    DIM = 3 * (HUE_BINS + ACHROM_BINS) + 9  # 63

    _ZONE_SLICES = (
        (0, 15, float(np.sqrt(0.55))),   # Upper torso [0.16..0.46 H]
        (13, 24, float(np.sqrt(0.20))),  # Mid body    [0.42..0.64 H]
        (20, 34, float(np.sqrt(0.25))),  # Lower body  [0.56..0.84 H]
    )
    _CORE_W = 12
    _CORE_H = 34

    def __init__(self) -> None:
        self.total_boxes = 0
        self.total_time_s = 0.0
        self._hw_scale = float(np.sqrt(self.HIST_WEIGHT))
        self._lw_scale = float(np.sqrt(self.LAB_WEIGHT))

    def extract_one(self, image_bgr: np.ndarray, box_xyxy: np.ndarray) -> np.ndarray:
        img_h, img_w = image_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        x1 = max(0.0, min(x1, img_w - 1.0))
        x2 = max(x1 + 1.0, min(x2, float(img_w)))
        y1 = max(0.0, min(y1, img_h - 1.0))
        y2 = max(y1 + 1.0, min(y2, float(img_h)))
        bw = x2 - x1
        bh = y2 - y1

        cx1 = max(0, min(int(round(x1 + 0.24 * bw)), img_w - 1))
        cx2 = max(cx1 + 1, min(int(round(x2 - 0.24 * bw)), img_w))
        cy1 = max(0, min(int(round(y1 + 0.16 * bh)), img_h - 1))
        cy2 = max(cy1 + 1, min(int(round(y1 + 0.84 * bh)), img_h))

        core = image_bgr[cy1:cy2, cx1:cx2]
        ch, cw = core.shape[:2]
        interp = cv2.INTER_AREA if (ch > self._CORE_H or cw > self._CORE_W) else cv2.INTER_LINEAR
        small = cv2.resize(core, (self._CORE_W, self._CORE_H), interpolation=interp)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)

        nbins = self.HUE_BINS + self.ACHROM_BINS
        h_full = np.empty(3 * nbins, dtype=np.float32)
        l_full = np.empty(9, dtype=np.float32)

        for z_idx, (r0, r1, zscale) in enumerate(self._ZONE_SLICES):
            zh = hsv[r0:r1, :, 0].ravel()
            zs = hsv[r0:r1, :, 1].ravel()
            zv = hsv[r0:r1, :, 2].ravel()

            chrom = (zs >= self.SAT_THRESH) & (zv >= self.VAL_THRESH)
            hist = np.zeros(nbins, dtype=np.float32)
            if np.any(chrom):
                hb = np.minimum((zh[chrom].astype(np.int32) * self.HUE_BINS) // 180, self.HUE_BINS - 1)
                hist[: self.HUE_BINS] = np.bincount(hb, minlength=self.HUE_BINS)
            achrom = ~chrom
            if np.any(achrom):
                vb = np.minimum((zv[achrom].astype(np.int32) * self.ACHROM_BINS) // 256, self.ACHROM_BINS - 1)
                hist[self.HUE_BINS :] = np.bincount(vb, minlength=self.ACHROM_BINS)
            total = float(hist.sum())
            if total > 0.0:
                hist /= total
            else:
                hist[:] = 1.0 / nbins
            h_full[z_idx * nbins : (z_idx + 1) * nbins] = np.sqrt(hist, dtype=np.float32) * zscale

            zlab = lab[r0:r1]
            ml = float(zlab[:, :, 0].mean()) / 255.0
            ma = float(np.clip((float(zlab[:, :, 1].mean()) - 128.0) / 64.0, -1.0, 1.0))
            mb = float(np.clip((float(zlab[:, :, 2].mean()) - 128.0) / 64.0, -1.0, 1.0))
            lv = np.array([ml, ma, mb], dtype=np.float32)
            ln = float(np.linalg.norm(lv))
            if ln > 1e-6:
                lv /= ln
            l_full[z_idx * 3 : (z_idx + 1) * 3] = lv * zscale

        hn = float(np.linalg.norm(h_full))
        if hn > 1e-8:
            h_full /= hn
        ln = float(np.linalg.norm(l_full))
        if ln > 1e-8:
            l_full /= ln

        vec = np.empty(self.DIM, dtype=np.float32)
        vec[: 3 * nbins] = h_full * self._hw_scale
        vec[3 * nbins :] = l_full * self._lw_scale
        vn = float(np.linalg.norm(vec))
        if vn > 1e-8:
            vec /= vn
        return vec

    def extract_batch(self, image_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> tuple[np.ndarray, list[BoxGeometry]]:
        started = time.perf_counter()
        img_h, img_w = image_bgr.shape[:2]
        n = len(boxes_xyxy)
        if n == 0:
            return np.empty((0, self.DIM), dtype=np.float32), []
        feats = np.empty((n, self.DIM), dtype=np.float32)
        geoms: list[BoxGeometry] = []
        for i in range(n):
            feats[i] = self.extract_one(image_bgr, boxes_xyxy[i])
            geoms.append(box_geometry(boxes_xyxy[i], img_w, img_h))
        self.total_time_s += time.perf_counter() - started
        self.total_boxes += n
        return feats, geoms
