# Zero-NN ReID: Reliability-Aware Non-Neural Appearance Association for Resource-Constrained Multi-Person Tracking

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C99](https://img.shields.io/badge/C99-Zero%20Heap%20%7C%200%20KB%20Weights-brightgreen.svg)](c99/zero_nn_mcu.c)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](zero_nn_reid/)

**Zero-NN ReID** replaces heavyweight neural Re-ID backbones (e.g., 512-D OSNet-AIN x1.0, `8,474.6 KB` FP32, `115.6 ms/crop` on 4-thread CPU) with a **0 KB, 63-D Core-Crop 3-Zone HSV-6V Hellinger + CIE Lab descriptor** paired with **three generalizable reliability-aware association rules**:

1. **Confidence-Gated Stage-1 ReID**: Disables appearance override for low-confidence detections (`s < 0.50`) so noisy detector false positives cannot hijack or resurrect ghost tracks.
2. **Overlap-Frozen Clean EMA**: Freezes a track's pre-occlusion appearance template whenever its matched box overlaps heavily (`min-area overlap > 0.35`) with another pedestrian.
3. **Wider-Gate Margin-Verified Lost-Track Re-ID**: Recovers `Lost` tracks returning outside the strict `IoU >= 0.50` proximity gate via `0.82 * ColorLab + 0.18 * BoxGeometry` (`sim >= 0.78`, competitive margin `>= 0.05`).

---

## Frozen Zero-Shot Benchmark Summary (`YOLO11n@640`, $K_D = 1$, 106 Sequences)

All trackers share identical detections and pinned official `TrackEval` (`12c8791b`). Zero hyperparameters were changed across benchmarks. Paired 95% confidence intervals are computed over per-sequence deltas (`10,000` bootstrap resamples, seed=2026).

| Benchmark (Seqs) | Metric | Motion-Only BoT-SORT (`0 KB`) | Stock BoT-SORT + OSNet (`8.5 MB`) | **Proposed Zero-NN ReID (`0 KB`)** | Matched-Rules OSNet Ref (`8.5 MB`) | Paired Δ vs. Stock OSNet (`95% CI`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **PersonPath22 Test74** (74) | HOTA / AssA | 33.64 / 36.72 | 34.25 / 37.91 | **34.64 / 38.92** | 35.11 / 39.95 | **+0.38** `[+0.09, +0.67]` / **+0.99** `[+0.40, +1.59]` |
| **MOT17 Train** (7) | HOTA / AssA | 35.47 / 45.44 | 35.79 / 46.10 | **36.62 / 48.41** | 36.54 / 48.14 | **+1.15** `[+0.42, +1.95]` / **+2.84** `[+1.41, +4.40]` |
| **DanceTrack Val** (25) | HOTA / AssA | 33.28 / 20.15 | 34.77 / 22.01 | **37.09 / 25.13** | 37.21 / 25.21 | **+2.21** `[+0.73, +3.92]` / **+3.27** `[+1.19, +5.74]` |
| **Pooled All** (106) | AssA | — | — | **72 wins / 33 losses / 1 tie** | — | **+1.65** `[+0.98, +2.41]`, $p = 8.78 \times 10^{-6}$ |

*Note*: Combined corpus metrics (left) are official TrackEval sequence-pooled aggregates; paired $\Delta$ and 95% CIs (right) are unweighted per-sequence means across all sequences in each benchmark. On `MOT17-SDP` (`K_D=1`), Zero-NN ReID reaches **53.64 HOTA / 53.75 AssA** vs. 53.18 / 52.85 for Stock BoT-SORT+OSNet (`116.6%` / `118.1%` incremental neural-reference gain capture).

---

## Quickstart (Python)

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

```python
import cv2
import numpy as np
from zero_nn_reid import ZeroNNReIDTracker

tracker = ZeroNNReIDTracker(fps=30.0)
# dets: (N, 5) float32 array of [x1, y1, x2, y2, score] from any person detector
tracks = tracker.update(frame_bgr, dets)
# On detector-skip frames (K_D > 1):
pred_tracks = tracker.predict_only()
```

---

## Static-Memory Pure C99 Implementation (`0` Heap, `0 KB` Neural Weights)

The standalone C99 implementation in [`c99/zero_nn_mcu.c`](c99/zero_nn_mcu.c) compiles cleanly under `gcc -O3 -std=c99 -Wall -Wextra -Werror` (**0 warnings**) and implements the full 63-D Core-Crop HSV-6V Hellinger + CIE Lab extractor, 8-state XYWH Kalman filter, extended Hungarian solver, and all three reliability-aware association rules with **zero dynamic memory allocation** (`malloc`-free):

- **Static state (`sizeof(ZnnTracker)`)**: `37,052 B` (`36.2 KiB`) for `32/32` | `54,108 B` (`52.8 KiB`) for `32/64`
- **Python↔C99 Parity (`MOT17-02-SDP`, 600 frames)**: `0.9976` mean descriptor cosine (`99.5 us/box`), `29.87` vs. `30.01` HOTA (`Δ = -0.133`), `19.52` vs. `19.59` MOTA (`Δ = -0.070`), running at **`0.786 ms/frame` (`1,271.7 FPS`)**
- **Host C99 Crowd-Size Scaling (1080p)**: `0.158 ms/f` (`6,316 FPS`) at `N=2` → `0.612 ms/f` (`1,635 FPS`) at `N=8` → `1.218 ms/f` (`821 FPS`) at `N=16` → `2.536 ms/f` (`394 FPS`) at `N=32`

```bash
make all
make test
```

---

## Repository Structure

```text
zero_nn_reid_repo/
├── zero_nn_reid/           # Self-contained Python package (descriptor + tracker)
├── c99/                    # Zero-heap strict C99 engine + host crowd-scaling benchmark
├── tests/                  # Unit tests (descriptor norms, geometry gating, occlusion recovery)
├── Makefile                # Strict C99 build (-O3 -std=c99 -Wall -Wextra -Werror)
├── requirements.txt        # Pinned Python dependencies
├── CITATION.cff            # Citation metadata
└── LICENSE                 # MIT License
```

## License & Citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for BibTeX/CFF citation details.
