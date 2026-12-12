"""Quick local microbenchmark for the 63-D Core-Crop HSV-6V Hellinger + CIE Lab descriptor."""

from __future__ import annotations

import argparse
import time

import numpy as np

from zero_nn_reid import FastZoneColorLabExtractor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", type=int, default=1000, help="Number of boxes to time.")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    xs = rng.uniform(50, 1750, size=args.boxes)
    ys = rng.uniform(50, 800, size=args.boxes)
    ws = rng.uniform(48, 140, size=args.boxes)
    hs = ws * rng.uniform(2.0, 2.8, size=args.boxes)
    boxes = np.column_stack((xs, ys, xs + ws, ys + hs)).astype(np.float32)

    ext = FastZoneColorLabExtractor()
    # Warmup
    ext.extract_batch(img, boxes[:20])
    ext.total_boxes = 0
    ext.total_time_s = 0.0

    t0 = time.perf_counter()
    feats, _ = ext.extract_batch(img, boxes)
    dt = time.perf_counter() - t0

    ms_box = 1000.0 * dt / args.boxes
    print(f"Zero-NN 63-D Python Extractor Benchmark ({args.boxes} boxes on 1080p frame):")
    print(f"  Descriptor shape : {feats.shape} ({feats.shape[1] * 4} bytes FP32, 0 KB model weights)")
    print(f"  Mean L2 norm     : {float(np.linalg.norm(feats, axis=1).mean()):.6f}")
    print(f"  Latency / box    : {ms_box:.4f} ms/box ({1000.0 / ms_box:,.0f} boxes/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
