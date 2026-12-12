"""Run Zero-NN ReID end-to-end on any video file or live webcam with YOLO11n.

Examples:
    python examples/track_video.py --source path/to/video.mp4 --save-video tracked.mp4
    python examples/track_video.py --source 0 --kd 2 --show
    python examples/track_video.py --source video.mp4 --imgsz 320 --save-mot tracks.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO

from zero_nn_reid import ZeroNNReIDTracker


def _color_for_id(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 2654435761 & 0xFFFFFFFF)
    c = rng.integers(60, 240, size=3)
    return int(c[0]), int(c[1]), int(c[2])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Video file path or webcam index (e.g., 0).")
    parser.add_argument("--weights", default="yolo11n.pt", help="Ultralytics YOLO person detector weights.")
    parser.add_argument("--imgsz", type=int, default=640, help="Detector input resolution (e.g., 640 or 320).")
    parser.add_argument("--conf", type=float, default=0.10, help="Detector minimum confidence threshold.")
    parser.add_argument("--kd", type=int, default=1, help="Detector stride K_D (1=every frame, 2/3=skip frames).")
    parser.add_argument("--device", default="cpu", help="Inference device for YOLO detector (cpu, cuda:0, mps).")
    parser.add_argument("--save-video", type=Path, default=None, help="Optional path to save annotated MP4.")
    parser.add_argument("--save-mot", type=Path, default=None, help="Optional path to save MOTChallenge-format .txt.")
    parser.add_argument("--show", action="store_true", help="Display live annotated window (press 'q' to quit).")
    args = parser.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save_video is not None:
        args.save_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.save_video), fourcc, fps, (width, height))

    detector = YOLO(args.weights)
    tracker = ZeroNNReIDTracker(fps=fps)

    mot_lines: list[str] = []
    frame_idx = 0
    t_trk_total = 0.0
    t_all0 = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1

            if (frame_idx - 1) % args.kd == 0:
                res = detector.predict(
                    frame,
                    device=args.device,
                    classes=[0],
                    conf=args.conf,
                    imgsz=args.imgsz,
                    iou=0.70,
                    verbose=False,
                )[0]
                if res.boxes is not None and len(res.boxes):
                    dets = res.boxes.data[:, :5].cpu().numpy().astype(np.float32)
                else:
                    dets = np.empty((0, 5), dtype=np.float32)
                t0 = time.perf_counter()
                tracks = tracker.update(frame, dets)
                t_trk_total += time.perf_counter() - t0
            else:
                t0 = time.perf_counter()
                tracks = tracker.predict_only()
                t_trk_total += time.perf_counter() - t0

            for tr in tracks:
                tid = tr["track_id"]
                x1, y1, x2, y2 = tr["xyxy"]
                score = tr["score"]
                mot_lines.append(
                    f"{frame_idx},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{score:.4f},1,-1,-1\n"
                )
                if writer is not None or args.show:
                    col = _color_for_id(tid)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                    cv2.putText(
                        frame,
                        f"ID {tid} ({score:.2f})",
                        (int(x1), max(16, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        col,
                        2,
                        cv2.LINE_AA,
                    )

            if writer is not None or args.show:
                trk_fps = frame_idx / max(1e-9, t_trk_total)
                cv2.putText(
                    frame,
                    f"Zero-NN ReID | Frame {frame_idx} | Active: {len(tracks)} | Tracker: {trk_fps:.0f} FPS (K_D={args.kd})",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                if writer is not None:
                    writer.write(frame)
                if args.show:
                    cv2.imshow("Zero-NN ReID", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if args.save_mot is not None:
        args.save_mot.parent.mkdir(parents=True, exist_ok=True)
        args.save_mot.write_text("".join(mot_lines), encoding="utf-8")

    elapsed = time.perf_counter() - t_all0
    print(
        f"Processed {frame_idx} frames in {elapsed:.2f}s "
        f"(end-to-end {frame_idx / max(1e-9, elapsed):.1f} FPS | "
        f"Zero-NN tracker-only {frame_idx / max(1e-9, t_trk_total):.1f} FPS, "
        f"{1000.0 * t_trk_total / max(1, frame_idx):.3f} ms/frame)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
