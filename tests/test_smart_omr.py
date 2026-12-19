"""Unit tests for SmartOMR geometry, synthesis, models & scoring logic."""

import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from smart_omr.baselines import predict_adaptive_local_threshold, predict_global_otsu
from smart_omr.geometry import (
    apply_homography_points,
    extract_bubble_patches,
    polygon_iou,
    rectify_sheet,
    solve_homography,
)
from smart_omr.layout import (
    CANONICAL_CORNERS,
    CLASS_BLANK,
    CLASS_CROSSED,
    CLASS_ERASED,
    CLASS_FILLED,
    LAYOUT,
    TOTAL_BUBBLES,
)
from smart_omr.models import (
    BubbleCNNPlain,
    BubbleSENet,
    CornerNetDSNT,
    CornerNetFC,
    dsnt_loss,
)
from smart_omr.pipeline import decode_sheet_predictions
from smart_omr.synth import render_captured_photo


class TestSmartOMR(unittest.TestCase):
    def test_dlt_homography_exact_roundtrip(self):
        src = np.array(CANONICAL_CORNERS, dtype=np.float64)
        dst = np.array([[90.0, 60.0], [580.0, 110.0], [620.0, 710.0], [45.0, 665.0]], dtype=np.float64)
        H = solve_homography(src, dst)
        mapped = apply_homography_points(H, src)
        self.assertLess(float(np.abs(mapped - dst).max()), 1e-9)

        H_inv = solve_homography(dst, src)
        back = apply_homography_points(H_inv, dst)
        self.assertLess(float(np.abs(back - src).max()), 1e-9)

    def test_polygon_iou_identity(self):
        q = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
        self.assertAlmostEqual(polygon_iou(q, q), 1.0, places=3)

    def test_synthesis_rectification_and_roi_extraction(self):
        rng = np.random.default_rng(123)
        photo, gt, _ = render_captured_photo(rng, tier="hard", photo_size=768)
        self.assertEqual(photo.size, (768, 768))
        self.assertEqual(len(gt.exam_id), 8)
        self.assertEqual(len(gt.mcq_answers), 40)
        self.assertEqual(gt.bubble_states.shape, (TOTAL_BUBBLES,))

        # Rectify with +10px perturbation and verify fiducial refinement snaps back
        perturbed = gt.corners_px + np.array([[8, -7], [-9, 8], [7, 9], [-8, -6]], dtype=np.float32)
        rect, info = rectify_sheet(photo, perturbed, refine_fiducials=True)
        self.assertTrue(info["refined"])
        patches = extract_bubble_patches(rect, LAYOUT)
        self.assertEqual(patches.shape, (TOTAL_BUBBLES, 32, 48))
        self.assertGreaterEqual(float(patches.min()), 0.0)
        self.assertLessEqual(float(patches.max()), 1.0)

        p_otsu, _ = predict_global_otsu(patches)
        p_loc, _ = predict_adaptive_local_threshold(patches)
        self.assertEqual(p_otsu.shape, (TOTAL_BUBBLES,))
        self.assertEqual(p_loc.shape, (TOTAL_BUBBLES,))

    def test_models_forward_and_backward(self):
        x_img = torch.rand(2, 3, 256, 256)
        gt_c = torch.rand(2, 4, 2)

        m_fc = CornerNetFC()
        c_fc, _ = m_fc(x_img)
        self.assertEqual(c_fc.shape, (2, 4, 2))

        m_dsnt = CornerNetDSNT()
        c_d, hm_d = m_dsnt(x_img)
        self.assertEqual(c_d.shape, (2, 4, 2))
        self.assertEqual(hm_d.shape, (2, 4, 64, 64))
        loss = dsnt_loss(c_d, hm_d, gt_c)
        loss.backward()

        x_p = torch.rand(8, 1, 32, 48)
        for cls_model in (BubbleCNNPlain(), BubbleSENet()):
            out = cls_model(x_p)
            self.assertEqual(out.shape, (8, 4))
            out.sum().backward()

    def test_decode_and_confidence_alerts(self):
        preds = np.full((TOTAL_BUBBLES,), CLASS_BLANK, dtype=np.int64)
        probs = np.zeros((TOTAL_BUBBLES, 4), dtype=np.float32)
        probs[:, CLASS_BLANK] = 0.99

        # Fill exam ID "12345678"
        for col in range(8):
            idx = col * 10 + (col + 1)
            preds[idx] = CLASS_FILLED
            probs[idx] = [0.01, 0.98, 0.005, 0.005]

        # Fill Q1=A (high conf), Q2=B (low conf -> alert!), Q3 multi-mark A&C (-> alert!), Q4 erased on A + filled on D
        q_base = 80
        preds[q_base + 0] = CLASS_FILLED
        probs[q_base + 0] = [0.01, 0.98, 0.005, 0.005]

        preds[q_base + 4 + 1] = CLASS_FILLED
        probs[q_base + 4 + 1] = [0.10, 0.72, 0.15, 0.03]  # < 0.90 -> low_confidence alert

        preds[q_base + 8 + 0] = CLASS_FILLED
        preds[q_base + 8 + 2] = CLASS_FILLED
        probs[q_base + 8 + 0] = [0.01, 0.97, 0.01, 0.01]
        probs[q_base + 8 + 2] = [0.01, 0.96, 0.02, 0.01]

        preds[q_base + 12 + 0] = CLASS_ERASED
        probs[q_base + 12 + 0] = [0.01, 0.01, 0.97, 0.01]
        preds[q_base + 12 + 3] = CLASS_FILLED
        probs[q_base + 12 + 3] = [0.01, 0.98, 0.005, 0.005]

        eid, mcqs, score, alerts = decode_sheet_predictions(
            preds, probs, conf_threshold=0.90, answer_key=[0, 1, 0, 3] + [0] * 36
        )
        self.assertEqual(eid, "12345678")
        self.assertEqual(mcqs[:4], [0, 1, -2, 3])
        self.assertEqual(score, 3)  # Q1, Q2, Q4 correct; Q3 multi-mark invalid
        alert_labels = {a.item_label for a in alerts}
        self.assertIn("Q02", alert_labels)
        self.assertIn("Q03", alert_labels)


if __name__ == "__main__":
    unittest.main()
