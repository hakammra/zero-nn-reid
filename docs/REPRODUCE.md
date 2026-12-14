# Reproducing the Paper Benchmarks

This document records the exact protocol, pinned external commits, and evaluation commands used in our IEEE TCSVT study.

---

## 1. Zero-Leakage Protocol

1. **Development Split (Stage A — Tuning Only)**:
   - 15 verified no-crowd clips from the official **PersonPath22 TRAIN** split (`6,273` frames).
   - All descriptor choices (`52% × 68%` core crop, `12×34` resize, 3 overlapping zones `[0.55, 0.20, 0.25]`, `0.84` HSV-6V Hellinger + `0.16` CIE Lab) and association thresholds (`new_track_thresh=0.50`, `overlap_freeze=0.35`, `lost_min_sim=0.78`, `lost_min_margin=0.05`, `geom_weight=0.18`) were frozen on the original Stage-A runs before held-out evaluation (the expanded 36-config design/sensitivity table in the paper is a retrospective characterization on the same 15 TRAIN clips).
2. **Held-Out Evaluation Splits (106 Unseen Sequences, `82,593` Frames — Frozen)**:
   - **PersonPath22 Test74**: All 74 hosted official TEST clips (`51,769` frames), scored against the official authors' GT archive (`person_path_22_data.zip`, SHA-256 `46f57ff6965e5633d1cd8f1c964163e2299fc8f2fb0179e1cdce8d56c0399f50`).
   - **MOT17 (Train split)**: All 7 official training sequences (`5,316` frames), used purely as a held-out evaluation set (no test-server results).
   - **DanceTrack (Val split)**: All 25 official validation sequences (`25,508` frames), used purely as a held-out evaluation set (no test-server results).

---

## 2. Pinned Dependencies, Provenance & External Baselines

| Component | Exact Version / Commit / Source |
| :--- | :--- |
| **TrackEval** | `JonathonLuiten/TrackEval` commit `12c8791b303e0a0b50f753af204249e622d0281a` |
| **Ultralytics / YOLO11n** | `ultralytics==8.4.63`, `lap==0.5.12`, `yolo11n.pt` (person class `0`, `conf >= 0.10`, NMS `IoU = 0.70`) |
| **Official OC-SORT** | `noahcao/OC_SORT` commit `8462e7e729a93ccd3bd995c0a79a890336cb3a0b` (`Default Score`: `det_thresh=0.60, use_byte=False`; `0.50 + BYTE`: `det_thresh=0.50, use_byte=True`) |
| **Compact Neural ReID** | `OSNet-x0.25` (`osnet_x0_25_msmt17.pt`, `201,864` backbone params, `788.5 KiB` FP32) |
| **Full Neural ReID** | `OSNet-AIN x1.0` (`osnet_ain_ms_d_c.pth.tar`, `2,169,508` backbone params, `8,474.6 KiB = 8.28 MiB` FP32) |
| **Shared Tracker Settings** | `track_high_thresh=0.35`, `track_low_thresh=0.10`, `new_track_thresh=0.50`, `match_thresh=0.80`, `proximity_thresh=0.50`, `gmc_method=none`, `track_buffer=max(1, floor(0.75 * fps))` |
| **Unified Evaluation Runner** | `tracker_paper/run_tcsvt_suite.py` (SHA-256 `F6D9B41FE2E5DAB8385BAF1D4CC3EA3872D57508A3E7C6860087993681F86753`); `zero_nn_reid/tracker.py` matches its geometry-seeding rule |

---

## 3. Verifying the Pure-C99 Engine & Host Scaling

```bash
# Strict ANSI/ISO C99 build (0 warnings) for 32/64 capacity preset
make clean && make all MAX_TRACKS=32 MAX_DETS=64
./c99/demo_benchmark

# Also test the compact 32/32 capacity preset (37,052 B static struct)
make clean && make all MAX_TRACKS=32 MAX_DETS=32
./c99/demo_benchmark
```

Expected host C99 measurements (`gcc -O3 -std=c99 -Wall -Wextra -Werror`; tracker library is `malloc`-free while `demo_benchmark.c` allocates its test frame via `calloc`):
- `sizeof(ZnnTracker)`: `37,052 B` (`36.2 KiB`) for `32/32` | `54,108 B` (`52.8 KiB`) for `32/64` (excluding call-stack workspace, caller buffers, and frame storage)
- Native descriptor extraction: `~99.5 us/box` (`0.99764` mean cosine, `0.98837` min across 200 real crops vs. OpenCV/Python)
- Single-sequence host replay (`MOT17-02-SDP` with `YOLO11n@640` detections, 600 frames): `29.872` vs. `30.005` HOTA (`Δ = -0.133`), `51.263` vs. `51.615` AssA (`Δ = -0.352`), `39` vs. `28` IDSW, running at `0.786 ms/frame` (`1,271.7 FPS`) — close but not identical due to the four documented geometry/emission/pool differences in Sec. V-B of the manuscript.

---

## 4. Statistical Verification

All sequence-level confidence intervals use **10,000 paired bootstrap resamples** (`seed=2026`), paired two-sided **Wilcoxon signed-rank tests**, and separate per-metric **Holm–Bonferroni** family-wise error corrections across the 3-benchmark `YOLO11n@640` ($K_D=1$) unified single-pass family (with pooled 106-sequence tests reported separately).
