"""Reliability-Aware Zero-NN ReID Multi-Person Tracker (BoT-SORT backbone, 0 KB neural ReID).

Three generalizable reliability-aware rules around any unit-norm appearance vector:
  1. Confidence-Gated Stage-1 ReID: disables appearance override for low-confidence detections
     (score < new_track_thresh = 0.50), preventing false positives from hijacking/resurrecting tracks.
  2. Overlap-Frozen Clean EMA: freezes pre-occlusion smooth_feat when a matched box overlaps
     heavily (min-area overlap > 0.35) with another pedestrian.
  3. Wider-Gate Margin-Verified Lost-Track Re-ID: reconnects Lost tracks returning outside the
     IoU>=0.50 proximity gate using 0.82*ColorLab + 0.18*BoxGeometry with sim>=0.78 & margin>=0.05.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MethodType, SimpleNamespace

import numpy as np

from .descriptor import BoxGeometry, FastZoneColorLabExtractor, geometry_similarity


@dataclass
class _TrackAppState:
    geom: BoxGeometry | None = None
    last_ref_frame: int = -1
    seed_count: int = 0


def overlapped_high_indices(boxes_high: np.ndarray, max_overlap: float = 0.35) -> set[int]:
    """Return indices of boxes whose min-area overlap with any other box exceeds max_overlap."""
    n = len(boxes_high)
    if n < 2:
        return set()
    b = np.asarray(boxes_high, dtype=np.float64)
    areas = np.prod(np.maximum(0.0, b[:, 2:] - b[:, :2]), axis=1)
    inter_wh = np.maximum(0.0, np.minimum(b[:, None, 2:], b[None, :, 2:]) - np.maximum(b[:, None, :2], b[None, :, :2]))
    inter = np.prod(inter_wh, axis=2)
    np.fill_diagonal(inter, 0.0)
    smaller = np.minimum(areas[:, None], areas[None, :])
    ov = np.divide(inter, smaller, out=np.zeros_like(inter), where=smaller > 0)
    return {i for i in range(n) if float(np.max(ov[i])) > max_overlap}


def _default_cfg(fps: float, *, appearance_thresh: float = 0.72) -> dict:
    return dict(
        track_high_thresh=0.35,
        track_low_thresh=0.10,
        new_track_thresh=0.50,
        track_buffer=max(1, math.floor(0.75 * fps)),
        match_thresh=0.80,
        fuse_score=True,
        gmc_method="none",
        proximity_thresh=0.50,
        appearance_thresh=appearance_thresh,
        with_reid=True,
        model="auto",
    )


def build_zero_nn_reid_tracker(
    fps: float = 30.0,
    *,
    appearance_thresh: float = 0.72,
    geom_weight: float = 0.18,
    lost_min_sim: float = 0.78,
    lost_min_margin: float = 0.05,
    lost_max_center_h: float = 0.90,
):
    """Instantiate the frozen BoT-SORT subclass implementing all 3 reliability-aware rules."""
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.utils import matching

    cfg = _default_cfg(fps, appearance_thresh=appearance_thresh)

    class ZeroNNReIDBOTSORT(BOTSORT):
        def __init__(self):
            super().__init__(args=SimpleNamespace(**cfg))
            self.app_states: dict[int, _TrackAppState] = {}
            self.det_geoms: dict[int, BoxGeometry] = {}
            self.overlapped_high: set[int] = set()
            self.lost_reid_candidates = 0

        def set_frame_context_clean(self, geoms_by_high_idx: dict[int, BoxGeometry], overlapped_high: set[int]) -> None:
            self.det_geoms = geoms_by_high_idx
            self.overlapped_high = overlapped_high

        def _fused_sim(self, tr_feat, det_feat, tr_geom, det_geom) -> float:
            sim = float(np.clip(tr_feat @ det_feat, 0.0, 1.0))
            if geom_weight > 0.0 and tr_geom is not None and det_geom is not None:
                gsim, valid = geometry_similarity(tr_geom, det_geom)
                if valid:
                    sim = (1.0 - geom_weight) * sim + geom_weight * gsim
            return sim

        def get_dists(self, tracks, detections):
            n_t, n_d = len(tracks), len(detections)
            if n_t == 0 or n_d == 0:
                return np.empty((n_t, n_d), dtype=np.float64)

            iou_dists = matching.iou_distance(tracks, detections)
            ious = 1.0 - iou_dists
            dists_mask = iou_dists > (1.0 - self.proximity_thresh)
            costs = matching.fuse_score(iou_dists.copy(), detections) if self.args.fuse_score else iou_dists.copy()

            # Rule 1: Confidence-Gated Stage-1 ReID
            min_reid_conf = float(self.args.new_track_thresh)
            low_conf_mask = np.asarray([float(d.score) < min_reid_conf for d in detections], dtype=bool)
            if self.args.with_reid and self.encoder is not None:
                emb_dists = matching.embedding_distance(tracks, detections) / 2.0
                emb_dists[emb_dists > (1.0 - self.appearance_thresh)] = 1.0
                emb_dists[dists_mask] = 1.0
                if np.any(low_conf_mask):
                    emb_dists[:, low_conf_mask] = 1.0
                costs = np.minimum(costs, emb_dists)

            # Rule 3: Wider-Gate Margin-Verified Lost-Track Re-ID
            lost_indices = [i for i, t in enumerate(tracks) if t.state == TrackState.Lost and t.smooth_feat is not None]
            if not lost_indices:
                return costs

            active_indices = [i for i, t in enumerate(tracks) if t.state == TrackState.Tracked]
            det_on_active = np.any(ious[active_indices] >= 0.50, axis=0) if active_indices else np.zeros(n_d, dtype=bool)
            t_boxes = np.asarray([t.xyxy for t in tracks], dtype=np.float64)
            d_boxes = np.asarray([d.xyxy for d in detections], dtype=np.float64)
            has_tr_feat = [t.smooth_feat is not None for t in tracks]

            for i in lost_indices:
                tr = tracks[i]
                tr_h = max(1.0, float(t_boxes[i, 3] - t_boxes[i, 1]))
                tr_c = 0.5 * (t_boxes[i, :2] + t_boxes[i, 2:])
                st_i = self.app_states.get(int(tr.track_id))
                tr_geom = st_i.geom if st_i is not None else None

                for j, det in enumerate(detections):
                    if det.curr_feat is None or low_conf_mask[j] or det_on_active[j] or ious[i, j] >= self.proximity_thresh:
                        continue
                    det_h = max(1.0, float(d_boxes[j, 3] - d_boxes[j, 1]))
                    det_c = 0.5 * (d_boxes[j, :2] + d_boxes[j, 2:])
                    h_ratio = det_h / tr_h
                    dx = abs(float(det_c[0] - tr_c[0]))
                    dy = abs(float(det_c[1] - tr_c[1]))
                    if not (
                        ious[i, j] >= 0.08
                        or (dx <= lost_max_center_h * max(tr_h, det_h) and dy <= 0.55 * max(tr_h, det_h) and 0.65 <= h_ratio <= 1.50)
                    ):
                        continue
                    det_geom = self.det_geoms.get(int(det.idx))
                    sim = self._fused_sim(tr.smooth_feat, det.curr_feat, tr_geom, det_geom)
                    if sim < lost_min_sim:
                        continue

                    other_best = -1.0
                    for k in range(n_t):
                        if k == i or not has_tr_feat[k]:
                            continue
                        if ious[k, j] <= 0.05 and tracks[k].state != TrackState.Lost:
                            continue
                        st_k = self.app_states.get(int(tracks[k].track_id))
                        sk = self._fused_sim(
                            tracks[k].smooth_feat,
                            det.curr_feat,
                            st_k.geom if st_k is not None else None,
                            det_geom,
                        )
                        if sk > other_best:
                            other_best = sk
                    if other_best < 0.0 or (sim - other_best) >= lost_min_margin:
                        app_cost = (1.0 - sim) * 1.5
                        if ious[i, j] >= 0.15:
                            costs[i, j] = min(costs[i, j], 0.45 * costs[i, j] + 0.55 * app_cost)
                        else:
                            costs[i, j] = min(costs[i, j], min(self.args.match_thresh - 0.05, 0.35 + app_cost))
                        self.lost_reid_candidates += 1
            return costs

        def update(self, *args, **kwargs):
            # Rule 2: Overlap-Frozen Clean EMA
            prev_feats = {
                int(t.track_id): t.smooth_feat.copy()
                for t in self.tracked_stracks + self.lost_stracks
                if t.smooth_feat is not None
            }
            res = super().update(*args, **kwargs)
            retained = {int(t.track_id) for t in self.tracked_stracks + self.lost_stracks}
            self.app_states = {k: v for k, v in self.app_states.items() if k in retained}

            for tr in self.tracked_stracks:
                if not tr.is_activated or tr.frame_id != self.frame_id:
                    continue
                d_idx = int(tr.idx)
                if d_idx < 0:
                    continue
                tid = int(tr.track_id)
                if d_idx in self.overlapped_high and tid in prev_feats:
                    tr.smooth_feat = prev_feats[tid]
                    if tid in self.app_states:
                        continue
                st = self.app_states.setdefault(tid, _TrackAppState())
                geom = self.det_geoms.get(d_idx)
                if geom is not None and geom.border_clear:
                    if st.geom is None:
                        st.geom = geom
                    else:
                        keep = 0.85
                        st.geom = BoxGeometry(
                            height=keep * st.geom.height + (1.0 - keep) * geom.height,
                            width=keep * st.geom.width + (1.0 - keep) * geom.width,
                            aspect=keep * st.geom.aspect + (1.0 - keep) * geom.aspect,
                            y2=keep * st.geom.y2 + (1.0 - keep) * geom.y2,
                            cx=geom.cx,
                            border_clear=True,
                        )
            return res

    tracker = ZeroNNReIDBOTSORT()
    tracker.reset_id()

    # Controlled Stage-2 IoU-only low-confidence association & detector-skip predict_only
    orig_second = tracker._second_association

    def _iou_only_second(self, strack_pool, u_track, detections_second, activated, refind, lost):
        for det in detections_second:
            det.idx = -1
        orig_fuse = self.args.fuse_score
        try:
            self.args.fuse_score = False
            orig_second(strack_pool, u_track, detections_second, activated, refind, lost)
        finally:
            self.args.fuse_score = orig_fuse

    def _predict_only(self) -> None:
        self.frame_id += 1
        if self.tracked_stracks:
            self.multi_predict(self.tracked_stracks)
            for tr in self.tracked_stracks:
                if tr.is_activated:
                    tr.frame_id = self.frame_id
        if self.lost_stracks:
            self.multi_predict(self.lost_stracks)

    tracker._second_association = MethodType(_iou_only_second, tracker)
    tracker.predict_only = MethodType(_predict_only, tracker)
    return tracker


class ZeroNNReIDTracker:
    """High-level single-call wrapper combining FastZoneColorLabExtractor + ZeroNNReIDBOTSORT."""

    def __init__(self, fps: float = 30.0, **tracker_kwargs) -> None:
        self.extractor = FastZoneColorLabExtractor()
        self.tracker = build_zero_nn_reid_tracker(fps=fps, **tracker_kwargs)

    def update(self, frame_bgr: np.ndarray, detections_xyxy_score: np.ndarray) -> list[dict]:
        """Step tracker on one BGR frame and (N, 5) float array [x1, y1, x2, y2, score]."""
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.basetrack import TrackState

        h, w = frame_bgr.shape[:2]
        dets = np.asarray(detections_xyxy_score, dtype=np.float32)
        if dets.ndim != 2 or len(dets) == 0:
            dets = np.empty((0, 5), dtype=np.float32)
        n_d = len(dets)
        if n_d:
            boxes = dets[:, :4]
            scores = dets[:, 4]
            data = np.column_stack((boxes, scores, np.zeros(n_d, dtype=np.float32)))
            high_mask = scores >= 0.35
            high_idx = np.flatnonzero(high_mask)
            boxes_h = boxes[high_mask]
        else:
            data = np.empty((0, 6), dtype=np.float32)
            high_idx = np.empty((0,), dtype=np.int64)
            boxes_h = np.empty((0, 4), dtype=np.float32)

        feats = np.zeros((n_d, self.extractor.DIM), dtype=np.float32)
        hf, hg = self.extractor.extract_batch(frame_bgr, boxes_h)
        if len(high_idx):
            feats[high_idx] = hf
        self.tracker.set_frame_context_clean({k: hg[k] for k in range(len(hg))}, overlapped_high_indices(boxes_h))
        self.tracker.update(Boxes(data, orig_shape=(h, w)), img=None, feats=feats)

        outputs = []
        for tr in self.tracker.tracked_stracks:
            if tr.frame_id == self.tracker.frame_id and tr.state == TrackState.Tracked:
                x1, y1, x2, y2 = [float(v) for v in tr.xyxy]
                outputs.append({"track_id": int(tr.track_id), "xyxy": [x1, y1, x2, y2], "score": float(tr.score)})
        return outputs

    def predict_only(self) -> list[dict]:
        """Advance Kalman state on detector-skip frames (K_D > 1)."""
        from ultralytics.trackers.basetrack import TrackState

        self.tracker.predict_only()
        outputs = []
        for tr in self.tracker.tracked_stracks:
            if tr.frame_id == self.tracker.frame_id and tr.state == TrackState.Tracked:
                x1, y1, x2, y2 = [float(v) for v in tr.xyxy]
                outputs.append({"track_id": int(tr.track_id), "xyxy": [x1, y1, x2, y2], "score": float(tr.score)})
        return outputs
