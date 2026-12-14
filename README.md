<div align="center">

# Zero-NN ReID

### Reliability-Aware Non-Neural Appearance Association for Resource-Constrained Multi-Person Tracking

[![CI](https://github.com/hakammra/zero-nn-reid/actions/workflows/ci.yml/badge.svg)](https://github.com/hakammra/zero-nn-reid/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![C99](https://img.shields.io/badge/C99-Zero%20Heap%20%7C%200%20B%20ReID%20Weights-2ea44f.svg)](c99/zero_nn_mcu.c)

**Abdul Hakam** · **Charalampos Antoniadis**

[Overview](#-overview) • [Benchmark Results](#-benchmark-results) • [Installation](#-installation) • [Quickstart](#-quickstart) • [C99 Engine](#-pure-c99-engine) • [Reproducing Results](#-reproducing-paper-results) • [Citation](#-citation)

</div>

---

<p align="center">
  <img src="docs/assets/factorial_pareto.png" alt="5x2 Factorial Policy Gain and Accuracy vs Host Extraction Cost" width="96%"/>
</p>

## Overview

**Zero-NN ReID** is an online tracking-by-detection association framework that eliminates dedicated neural Re-ID backbones (**`0 B` learned appearance weights**; the upstream person detector remains neural) while outperforming motion-only trackers (ByteTrack, BoT-SORT, official `0.50 + BYTE` OC-SORT) and stock BoT-SORT equipped with compact (`OSNet-x0.25`, `788.5 KiB` FP32) or full (`OSNet-AIN x1.0`, `8.28 MiB` FP32) neural Re-ID models.

It combines two tightly coupled pieces:

1. **Compact 63-D Core-Crop Descriptor (`252 B` FP32 per template, `0 B` model weights)**:
   - Trims `24%` horizontally and `16%` vertically (`52% × 68%` interior garment core, rejecting `9.2×` background clutter vs. full boxes) and resizes once to `12×34`.
   - Extracts **54-D** three-zone HSV-6V Hellinger histograms (`12` chromatic Hue + `6` achromatic Value bins per zone, weights `0.55 / 0.20 / 0.25`) concatenated with **9-D** CIE Lab zone means (`0.84 / 0.16` L2-normalized weighting).
2. **Three Reliability-Aware Association Rules** *(validated across all 5 handcrafted & neural representations — positive in `20/20` held-out factorial cells)*:
   - **Rule 1 — Confidence-Gated Stage-1 ReID**: Disables appearance override when detection confidence `s < 0.50`, preventing low-confidence false positives from bypassing `fuse_score`.
   - **Rule 2 — Overlap-Frozen Clean EMA**: Freezes pre-occlusion `smooth_feat` and geometry whenever a matched box overlaps another pedestrian by `min-area overlap > 0.35`.
   - **Rule 3 — Margin-Verified Wider-Gate Lost-Track Re-ID**: Reconnects `Lost` tracks returning outside `IoU >= 0.50` using `0.82 * ColorLab + 0.18 * BoxGeometry` (`sim >= 0.78`, competitive margin `>= 0.05`).

<p align="center">
  <img src="docs/assets/core_crop.png" alt="Core Crop Background Rejection" width="76%"/>
</p>

---

## Benchmark Results

All thresholds were locked strictly on **15 PersonPath22 TRAIN clips** (`6,273` frames) and evaluated **frozen** across **106 unseen sequences (`82,593` frames)** using identical shared detections and pinned official `TrackEval` (`12c8791b`).

### 1. Held-Out Comparison (`YOLO11n@640`, $K_D = 1$)

| Tracker | ReID FP32 | PP22 Test74 (74 seqs)<br>HOTA / AssA / IDSW | MOT17 Train (7 seqs)<br>HOTA / AssA / IDSW | DanceTrack Val (25 seqs)<br>HOTA / AssA / IDSW | 4-Thread Host CPU<br>Extract / Box |
| :--- | ---: | :---: | :---: | :---: | ---: |
| ByteTrack | `0 B` | 32.89 / 35.84 / 3,009 | 34.53 / 43.67 / 508 | 30.46 / 18.00 / 3,133 | `0.00 ms` |
| BoT-SORT (Motion) | `0 B` | 33.64 / 36.72 / 2,952 | 35.47 / 45.44 / 493 | 33.28 / 20.15 / 2,840 | `0.00 ms` |
| Official `noahcao/OC_SORT` (`0.50 + BYTE`) | `0 B` | 34.10 / 37.30 / 3,305 | 35.66 / 45.43 / 290 | 32.88 / 19.80 / 3,904 | `0.00 ms` |
| Stock BoT-SORT + 63-D | `0 B` | 34.08 / 37.55 / 2,944 | 35.39 / 45.03 / 478 | 34.51 / 21.79 / 3,153 | `0.41–0.47 ms` (Py) |
| **Zero-NN ReID (Ours)** | **`0 B`** | **34.65 / 38.94 / 2,621** | **36.61 / 48.38 / 418** | **37.25 / 25.35 / 2,650** | **`0.41–0.47 ms` (Py) / `0.0995 ms` (C99)** |
| Stock BoT-SORT + `OSNet-x0.25` | `788.5 KiB` | 34.16 / 37.72 / 2,863 | 35.72 / 46.01 / 496 | 35.56 / 23.07 / 2,948 | `33.0–35.6 ms` (PyTorch, b=1) |
| Rules + `OSNet-x0.25` (Matched Ref) | `788.5 KiB` | 35.12 / 39.98 / 2,475 | 36.82 / 48.85 / 409 | 36.82 / 24.71 / 2,575 | `33.0–35.6 ms` (PyTorch, b=1) |
| Stock BoT-SORT + `OSNet-AIN x1.0` | `8.28 MiB` | 34.25 / 37.91 / 2,870 | 35.79 / 46.10 / 472 | 34.77 / 22.01 / 2,891 | `116.4–124.0 ms` (PyTorch, b=1) |
| Rules + `OSNet-AIN x1.0` (Matched Ref) | `8.28 MiB` | 35.17 / 40.08 / 2,481 | 36.59 / 48.27 / 411 | 37.24 / 25.27 / 2,561 | `116.4–124.0 ms` (PyTorch, b=1) |

- **Unified Paired Statistical Reliability** (`10,000` paired bootstrap resamples across all 106 sequences on `YOLO11n@640`, $K_D=1$):
  - vs. **BoT-SORT Motion**: `+1.83 HOTA [+1.31, +2.43]`, `+3.13 AssA [+2.36, +3.96]` (`83/18/5` wins, $p = 2.0 \times 10^{-11}$, Holm-significant on HOTA and AssA across all 3 benchmarks).
  - vs. **Stock BoT-SORT + OSNet-AIN x1.0**: `+0.89 HOTA [+0.45, +1.38]`, `+1.69 AssA [+1.00, +2.45]` (`73/32/1` AssA wins, $p = 5.7 \times 10^{-6}$, Holm-adjusted $p = 0.0464$ on HOTA and $\le 0.0229$ on AssA).
  - vs. **Matched Compact Reference (`Rules + OSNet-x0.25`)**: pooled `-0.10 HOTA [-0.41, +0.23]` (CI spans zero; Wilcoxon $p = 0.034$) and `-0.13 AssA [-0.65, +0.42]` ($p = 0.063$).
  - vs. **Matched Full Reference (`Rules + OSNet-AIN x1.0`)**: pooled `-0.33 HOTA [-0.60, -0.07]` and `-0.52 AssA [-0.99, -0.06]`.
- *Note on CPU timings*: OSNet timings reflect unoptimized FP32 PyTorch at batch size 1 (`76×–270×` slower than Python OpenCV 63-D; `340×–1,200×` slower than native C99); batched ONNX Runtime / OpenVINO would narrow the neural gap.

### 2. Central `5 × 2` Factorial Matrix (`Stock BoT-SORT → Proposed 3 Rules`, $K_D = 1$)

| Representation | PP22-Y640 (`ΔHOTA`) | MOT17-Y640 (`ΔHOTA`) | DanceTrack (`ΔHOTA`) | PP22-FCOS (`ΔHOTA`) |
| :--- | :---: | :---: | :---: | :---: |
| Global HSV-6V (18-D, `0 B`) | `33.80 → 34.13` (`+0.33`) | `35.51 → 36.76` (`+1.25`) | `33.83 → 34.66` (`+0.83`) | `34.95 → 37.89` (`+2.94`) |
| Zoned HSV-54 (54-D, `0 B`) | `34.05 → 34.66` (`+0.61`) | `35.37 → 36.55` (`+1.18`) | `34.56 → 37.22` (`+2.66`) | `37.31 → 40.60` (`+3.29`) |
| **Zero-NN 63-D (`0 B`)** | **`34.08 → 34.65` (`+0.57`)** | **`35.39 → 36.61` (`+1.22`)** | **`34.51 → 37.25` (`+2.73`)** | **`37.52 → 40.73` (`+3.21`)** |
| `OSNet-x0.25` (`788.5 KiB`) | `34.16 → 35.12` (`+0.96`) | `35.72 → 36.82` (`+1.11`) | `35.56 → 36.82` (`+1.26`) | `37.88 → 41.09` (`+3.20`) |
| `OSNet-AIN x1.0` (`8.28 MiB`) | `34.25 → 35.17` (`+0.92`) | `35.79 → 36.59` (`+0.80`) | `34.77 → 37.24` (`+2.47`) | `38.16 → 41.56` (`+3.40`) |

---

## Installation

```bash
git clone https://github.com/hakammra/zero-nn-reid.git
cd zero-nn-reid

# Recommended: install in editable mode (Python 3.10+)
pip install -e .
```

Verify your installation in seconds:

```bash
python -m unittest discover -s tests -v
python examples/benchmark_descriptor.py --boxes 1000
```

---

## Quickstart

### 1. Track Any Video or Webcam from CLI

```bash
# Track an MP4 video with YOLO11n@640 and save annotated output + MOTChallenge tracks
python examples/track_video.py \
  --source path/to/video.mp4 \
  --weights yolo11n.pt \
  --imgsz 640 \
  --kd 1 \
  --save-video outputs/tracked.mp4 \
  --save-mot outputs/tracks.txt

# Live webcam tracking with detector stride K_D=2 (detector every 2nd frame)
python examples/track_video.py --source 0 --kd 2 --show
```

### 2. Minimal Python API

```python
import cv2
import numpy as np
from ultralytics import YOLO
from zero_nn_reid import ZeroNNReIDTracker

detector = YOLO("yolo11n.pt")
tracker = ZeroNNReIDTracker(fps=30.0)

cap = cv2.VideoCapture("video.mp4")
frame_idx = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if frame_idx % 1 == 0:  # change 1 -> 2 or 3 for strided detection (K_D > 1)
        res = detector.predict(frame, classes=[0], conf=0.10, imgsz=640, verbose=False)[0]
        dets = res.boxes.data[:, :5].cpu().numpy() if len(res.boxes) else np.empty((0, 5))
        tracks = tracker.update(frame, dets)
    else:
        tracks = tracker.predict_only()
    frame_idx += 1
```

Each entry in `tracks` is `{"track_id": int, "xyxy": [x1, y1, x2, y2], "score": float}`.

---

## Pure C99 Engine

[`c99/zero_nn_mcu.c`](c99/zero_nn_mcu.c) is a self-contained, **zero-heap (`malloc`-free library; only the standalone demo harness allocates its test frame)** ANSI/ISO C99 implementation compiling cleanly with **`gcc -O3 -std=c99 -Wall -Wextra -Werror` (0 warnings)**:

- **Static state (`sizeof(ZnnTracker)`)**: `37,052 B` (`36.2 KiB`) for `32/32` | `54,108 B` (`52.8 KiB`) for `32/64` (excluding call-stack workspace, caller buffers, and frame storage)
- **Host Measured Agreement (`MOT17-02-SDP` with `YOLO11n@640` detections, 600 frames)**: `0.99764` mean descriptor cosine (`99.5 us/box`), `29.872` vs. `30.005` HOTA (`Δ = -0.133`), `51.263` vs. `51.615` AssA (`Δ = -0.352`), `19.520` vs. `19.590` MOTA (`Δ = -0.070`; `39` vs. `28` IDSW), running at **`0.786 ms/frame` (`1,271.7 FPS`)**
- **Synthetic 1080p Host Scaling (`ctypes` loop, moving boxes on one frame)**: `0.158 ms/f` (`6,316 FPS`) at `N=2` → `0.612 ms/f` (`1,635 FPS`) at `N=8` → `1.218 ms/f` (`821 FPS`) at `N=16` → `2.536 ms/f` (`394 FPS`) at `N=32`

<p align="center">
  <img src="docs/assets/c99_scaling.png" alt="Native C99 Crowd Scaling and Lost-Track Recovery Gap Durations" width="96%"/>
</p>

### Build & Run C99 Benchmark (Linux / macOS / WSL / MinGW)

```bash
# Build shared library (c99/libzero_nn_mcu.so) + standalone benchmark binary
make all

# Run crowd-size scaling benchmark (N = 2..32)
make test

# Optional: compile compact 32-track / 32-detection preset (36.2 KiB static state)
make clean && make all MAX_TRACKS=32 MAX_DETS=32 && make test
```

---

## Reproducing Paper Results

See **[`docs/REPRODUCE.md`](docs/REPRODUCE.md)** for the full zero-leakage split definitions, pinned `TrackEval` (`12c8791b`) & `noahcao/OC_SORT` (`8462e7e7`) commits, shared detector settings, and statistical testing protocol.

---

## Repository Structure

```text
zero-nn-reid/
├── .github/workflows/ci.yml      # Automated C99 strict build + Python 3.10/3.11 CI
├── zero_nn_reid/                 # Installable Python package
│   ├── __init__.py
│   ├── descriptor.py             # 63-D Core-Crop HSV-6V Hellinger + CIE Lab & BoxGeometry
│   └── tracker.py                # 3-Rule Reliability-Aware Association + BoT-SORT wrapper
├── c99/                          # Zero-heap pure C99 engine
│   ├── zero_nn_mcu.h
│   ├── zero_nn_mcu.c
│   └── demo_benchmark.c          # Standalone C99 crowd-size latency benchmark
├── examples/
│   ├── track_video.py            # End-to-end video / webcam tracking CLI (YOLO11n + Zero-NN)
│   └── benchmark_descriptor.py   # Local 63-D descriptor latency microbenchmark
├── tests/
│   └── test_zero_nn_reid.py      # Unit tests (descriptor norm/separation, geometry, occlusion recovery)
├── docs/
│   ├── REPRODUCE.md              # Full benchmark reproduction & pinned commit specification
│   └── assets/                   # Verified README figures
├── Makefile                      # Strict C99 build (-O3 -std=c99 -Wall -Wextra -Werror)
├── pyproject.toml                # Modern PEP 621 Python package configuration
├── requirements.txt
├── CITATION.cff
└── LICENSE                       # MIT License
```

---

## Citation

If you find this code or our findings useful in your research, please cite:

```bibtex
@misc{hakam2026zeronnreid,
  author       = {Hakam, Abdul and Antoniadis, Charalampos},
  title        = {{Zero-NN ReID}: Reliability-Aware Non-Neural Appearance Association for Resource-Constrained Multi-Person Tracking},
  year         = {2026},
  howpublished = {\url{https://github.com/hakammra/zero-nn-reid}}
}
```

## License

Released under the [MIT License](LICENSE).
