"""Unit tests for the standalone Zero-NN ReID Python package."""

from __future__ import annotations

import unittest

import numpy as np

from zero_nn_reid import (
    FastZoneColorLabExtractor,
    ZeroNNReIDTracker,
    box_geometry,
    geometry_similarity,
)
from zero_nn_reid.tracker import overlapped_high_indices


class TestZeroNNReID(unittest.TestCase):
    def _make_synthetic_frame(self) -> np.ndarray:
        img = np.full((320, 480, 3), 120, dtype=np.uint8)
        # Person A: red top, blue bottom
        img[60:140, 60:130] = (30, 30, 210)
        img[140:240, 60:130] = (200, 70, 40)
        # Person B: green top, dark gray bottom
        img[60:140, 260:330] = (40, 195, 50)
        img[140:240, 260:330] = (45, 45, 45)
        return img

    def test_descriptor_unit_norm_and_separation(self) -> None:
        img = self._make_synthetic_frame()
        ext = FastZoneColorLabExtractor()
        box_a = np.array([60, 60, 130, 240], dtype=np.float32)
        box_a_shift = np.array([63, 62, 133, 242], dtype=np.float32)
        box_b = np.array([260, 60, 330, 240], dtype=np.float32)

        fa = ext.extract_one(img, box_a)
        fa2 = ext.extract_one(img, box_a_shift)
        fb = ext.extract_one(img, box_b)

        self.assertEqual(fa.shape, (63,))
        self.assertAlmostEqual(float(np.linalg.norm(fa)), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(fb)), 1.0, places=5)
        self.assertGreater(float(fa @ fa2), 0.90)
        self.assertLess(float(fa @ fb), 0.55)

    def test_box_geometry_border_gating(self) -> None:
        g1 = box_geometry(np.array([100, 80, 160, 240]), 480, 320)
        g2 = box_geometry(np.array([110, 82, 170, 242]), 480, 320)
        g_edge = box_geometry(np.array([0, 80, 60, 240]), 480, 320)

        sim, valid = geometry_similarity(g1, g2)
        self.assertTrue(valid)
        self.assertGreater(sim, 0.90)

        _, valid_edge = geometry_similarity(g1, g_edge)
        self.assertFalse(valid_edge)

    def test_overlap_freeze_detection(self) -> None:
        boxes = np.array(
            [
                [50, 50, 120, 200],
                [70, 55, 140, 205],  # heavy overlap with box 0
                [300, 50, 370, 200],  # isolated
            ],
            dtype=np.float32,
        )
        ov = overlapped_high_indices(boxes, max_overlap=0.35)
        self.assertEqual(ov, {0, 1})

    def test_tracker_id_preservation_across_occlusion_and_skip(self) -> None:
        img = self._make_synthetic_frame()
        trk = ZeroNNReIDTracker(fps=30.0)

        dets_f1 = np.array([[60, 60, 130, 240, 0.88], [260, 60, 330, 240, 0.86]], dtype=np.float32)
        out1 = trk.update(img, dets_f1)
        self.assertEqual(len(out1), 2)
        id_a = [o["track_id"] for o in out1 if o["xyxy"][0] < 150][0]
        id_b = [o["track_id"] for o in out1 if o["xyxy"][0] > 200][0]

        # Predict-only frame (K_D > 1)
        out2 = trk.predict_only()
        self.assertEqual(len(out2), 2)

        # Person A briefly disappears for 3 frames while Person B stays tracked
        for _ in range(3):
            trk.update(img, np.array([[260, 60, 330, 240, 0.86]], dtype=np.float32))

        # Person A returns slightly shifted outside IoU=0.50 -> Lost-Track Zero-NN Re-ID recovers ID!
        img_ret = np.full((320, 480, 3), 120, dtype=np.uint8)
        img_ret[60:140, 105:175] = (30, 30, 210)
        img_ret[140:240, 105:175] = (200, 70, 40)
        img_ret[60:140, 260:330] = (40, 195, 50)
        img_ret[140:240, 260:330] = (45, 45, 45)
        out_ret = trk.update(
            img_ret,
            np.array([[105, 60, 175, 240, 0.89], [260, 60, 330, 240, 0.86]], dtype=np.float32),
        )
        id_a_ret = [o["track_id"] for o in out_ret if o["xyxy"][0] < 200][0]
        id_b_ret = [o["track_id"] for o in out_ret if o["xyxy"][0] > 200][0]
        self.assertEqual(id_a_ret, id_a)
        self.assertEqual(id_b_ret, id_b)


if __name__ == "__main__":
    unittest.main()
