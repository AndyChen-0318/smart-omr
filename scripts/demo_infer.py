"""CLI inference demo: grade any captured exam sheet image and export visual report + JSON."""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from smart_omr.layout import OPTIONS
from smart_omr.models import BubbleSENet, CornerNetDSNT
from smart_omr.pipeline import SmartOMRPipeline, render_grading_overlay
from smart_omr.synth import render_captured_photo


def main() -> None:
    parser = argparse.ArgumentParser(description="SmartOMR CLI End-to-End Answer Sheet Grader")
    parser.add_argument("--image", type=str, default="", help="Path to captured exam photo (empty = synthesize hard sample)")
    parser.add_argument("--tier", type=str, default="hard", choices=["clean", "normal", "hard"])
    parser.add_argument("--conf", type=float, default=0.90, help="Confidence review threshold")
    parser.add_argument("--out-img", type=str, default=os.path.join(ROOT, "outputs", "cli_demo_report.png"))
    parser.add_argument("--out-json", type=str, default=os.path.join(ROOT, "outputs", "cli_demo_report.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corner_model = CornerNetDSNT()
    bubble_model = BubbleSENet()
    corner_model.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", "corner_dsnt.pt"), map_location=device, weights_only=True))
    bubble_model.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", "bubble_senet.pt"), map_location=device, weights_only=True))
    pipe = SmartOMRPipeline(corner_model, bubble_model, device=device)

    gt_corners = None
    answer_key = None
    if args.image:
        photo = Image.open(args.image).convert("RGB")
    else:
        rng = np.random.default_rng(202604)
        photo, gt, _ = render_captured_photo(rng, tier=args.tier, photo_size=768)
        gt_corners = gt.corners_px
        answer_key = [a if a >= 0 else 0 for a in gt.mcq_answers]

    res = pipe.grade_photo(photo, answer_key=answer_key, conf_threshold=args.conf, refine_fiducials=True)
    vis = render_grading_overlay(photo, res, answer_key=answer_key, gt_corners_px=gt_corners)
    os.makedirs(os.path.dirname(args.out_img), exist_ok=True)
    vis.save(args.out_img)

    payload = {
        "exam_id": res.exam_id,
        "score": res.score,
        "max_score": res.max_score,
        "mcq_answers": [
            OPTIONS[a] if a >= 0 else ("BLANK" if a == -1 else "MULTI")
            for a in res.mcq_preds
        ],
        "needs_review": res.needs_review,
        "alerts": [a.__dict__ for a in res.alerts],
        "rectify_info": res.rectify_info,
        "latency_ms": res.latency_ms,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Exam ID: {res.exam_id} | Score: {res.score}/{res.max_score} | Alerts: {len(res.alerts)} | Total: {res.latency_ms['total']:.1f} ms")
    print(f"Saved report image -> {args.out_img}")
    print(f"Saved JSON payload -> {args.out_json}")


if __name__ == "__main__":
    main()
