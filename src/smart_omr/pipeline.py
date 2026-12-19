"""End-to-end SmartOMR inference, scoring, confidence review & visual report engine."""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from .geometry import extract_bubble_patches, rectify_sheet
from .layout import (
    BUBBLE_CLASSES,
    CANONICAL_H,
    CANONICAL_W,
    CLASS_BLANK,
    CLASS_CROSSED,
    CLASS_ERASED,
    CLASS_FILLED,
    ID_GROUPS,
    LAYOUT,
    MCQ_GROUPS,
    NUM_ID_DIGITS,
    NUM_QUESTIONS,
    OPTIONS,
)
from .synth import load_font


@dataclass
class ReviewAlert:
    """Single low-confidence or anomaly item flagged for human verification."""

    region: str          # "id" or "mcq"
    item_label: str      # e.g. "ID-Col3" or "Q19"
    reason: str          # e.g. "low_confidence", "multi_mark", "ambiguous_erased"
    confidence: float


@dataclass
class GradingResult:
    """Complete structured output from end-to-end SmartOMR grading."""

    pred_corners_px: np.ndarray          # (4, 2) float32
    rectified_sheet: Image.Image         # 640x880 RGB
    rectify_info: Dict[str, object]
    bubble_preds: np.ndarray             # (240,) int64 in {0..3}
    bubble_probs: np.ndarray             # (240, 4) float32
    exam_id: str                         # 8-char string ('?' if blank, '*' if multi)
    mcq_preds: List[int]                 # 40 items: 0..3 (A..D), -1 (blank), -2 (multi)
    score: Optional[int] = None
    max_score: int = NUM_QUESTIONS
    alerts: List[ReviewAlert] = field(default_factory=list)
    latency_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def needs_review(self) -> bool:
        return len(self.alerts) > 0


def decode_sheet_predictions(
    bubble_preds: np.ndarray,
    bubble_probs: np.ndarray,
    conf_threshold: float = 0.90,
    answer_key: Optional[List[int]] = None,
) -> Tuple[str, List[int], Optional[int], List[ReviewAlert]]:
    """Decode 240 bubble 4-class predictions into Exam ID, 40 MCQs, score & review alerts."""
    alerts: List[ReviewAlert] = []
    max_probs = bubble_probs.max(axis=1)

    # 1. Decode 8-digit Exam ID
    id_chars: List[str] = []
    for col in range(NUM_ID_DIGITS):
        grp = ID_GROUPS[col]
        idxs = [b.index for b in grp]
        filled = [b.option_idx for b in grp if int(bubble_preds[b.index]) == CLASS_FILLED]
        min_conf = float(max_probs[idxs].min())
        if len(filled) == 1:
            id_chars.append(str(filled[0]))
            if min_conf < conf_threshold:
                alerts.append(ReviewAlert("id", f"ID-{col + 1}", "low_confidence", min_conf))
        elif len(filled) == 0:
            id_chars.append("?")
            alerts.append(ReviewAlert("id", f"ID-{col + 1}", "missing_digit", min_conf))
        else:
            id_chars.append("*")
            alerts.append(ReviewAlert("id", f"ID-{col + 1}", "multi_mark", min_conf))
    exam_id = "".join(id_chars)

    # 2. Decode 40 MCQs
    mcq_preds: List[int] = []
    for q in range(NUM_QUESTIONS):
        grp = MCQ_GROUPS[q]
        idxs = [b.index for b in grp]
        filled = [b.option_idx for b in grp if int(bubble_preds[b.index]) == CLASS_FILLED]
        min_conf = float(max_probs[idxs].min())
        if len(filled) == 1:
            mcq_preds.append(int(filled[0]))
            if min_conf < conf_threshold:
                alerts.append(ReviewAlert("mcq", f"Q{q + 1:02d}", "low_confidence", min_conf))
        elif len(filled) == 0:
            mcq_preds.append(-1)
            if min_conf < conf_threshold:
                alerts.append(ReviewAlert("mcq", f"Q{q + 1:02d}", "low_confidence_blank", min_conf))
        else:
            mcq_preds.append(-2)
            alerts.append(ReviewAlert("mcq", f"Q{q + 1:02d}", "multi_mark", min_conf))

    # 3. Grade against answer key if provided
    score: Optional[int] = None
    if answer_key is not None:
        score = sum(
            1 for pred, key in zip(mcq_preds, answer_key) if pred >= 0 and pred == key
        )
    return exam_id, mcq_preds, score, alerts


class SmartOMRPipeline:
    """End-to-end two-stage PyTorch grading pipeline (CornerNet + Homography + BubbleSENet)."""

    def __init__(
        self,
        corner_model: torch.nn.Module,
        bubble_model: torch.nn.Module,
        device: Optional[torch.device] = None,
        use_fp16: bool = False,
        det_size: int = 256,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.det_size = det_size
        self.corner_model = corner_model.to(self.device).eval()
        self.bubble_model = bubble_model.to(self.device).eval()

    @torch.inference_mode()
    def predict_corners(self, photo: Image.Image) -> np.ndarray:
        """Predict 4 outer corners (TL, TR, BR, BL) in photo pixel coordinates."""
        w, h = photo.size
        resized = photo.resize((self.det_size, self.det_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        inp = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_fp16):
            coords_norm, _ = self.corner_model(inp)
        coords = coords_norm[0].float().cpu().numpy()
        coords[:, 0] *= float(w)
        coords[:, 1] *= float(h)
        return coords.astype(np.float32)

    @torch.inference_mode()
    def predict_bubbles(self, patches: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Classify all 240 bubble patches in a single batched GPU/CPU forward pass."""
        inp = torch.from_numpy(patches).unsqueeze(1).to(self.device)  # (240, 1, 32, 48)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_fp16):
            logits = self.bubble_model(inp)
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        preds = probs.argmax(axis=1).astype(np.int64)
        return preds, probs

    def grade_photo(
        self,
        photo: Image.Image,
        answer_key: Optional[List[int]] = None,
        conf_threshold: float = 0.90,
        refine_fiducials: bool = True,
    ) -> GradingResult:
        """Execute full end-to-end grading with per-stage wall-clock timing."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        corners = self.predict_corners(photo)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        rect, rect_info = rectify_sheet(photo, corners, refine_fiducials=refine_fiducials)
        patches = extract_bubble_patches(rect, LAYOUT)
        t2 = time.perf_counter()

        preds, probs = self.predict_bubbles(patches)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()

        exam_id, mcq_preds, score, alerts = decode_sheet_predictions(
            preds, probs, conf_threshold=conf_threshold, answer_key=answer_key
        )
        t4 = time.perf_counter()

        return GradingResult(
            pred_corners_px=corners,
            rectified_sheet=rect,
            rectify_info=rect_info,
            bubble_preds=preds,
            bubble_probs=probs,
            exam_id=exam_id,
            mcq_preds=mcq_preds,
            score=score,
            alerts=alerts,
            latency_ms={
                "corner_det": (t1 - t0) * 1000.0,
                "rectify_roi": (t2 - t1) * 1000.0,
                "bubble_cls": (t3 - t2) * 1000.0,
                "decode_score": (t4 - t3) * 1000.0,
                "total": (t4 - t0) * 1000.0,
            },
        )


def render_grading_overlay(
    photo: Image.Image,
    result: GradingResult,
    answer_key: Optional[List[int]] = None,
    gt_corners_px: Optional[np.ndarray] = None,
) -> Image.Image:
    """Render publication-grade side-by-side dark-lab visual grading report."""
    # Canvas: 1520 x 820 dark electric-violet lab style matching AndyChen Lab
    W, H = 1520, 820
    canvas = Image.new("RGB", (W, H), (10, 11, 20))
    draw = ImageDraw.Draw(canvas)

    f_h1 = load_font(22, chinese=True)
    f_h2 = load_font(15, chinese=True)
    f_body = load_font(13, chinese=True)
    f_mono = load_font(13, chinese=False)
    f_tiny = load_font(11, chinese=False)

    # Top header banner
    draw.rectangle([0, 0, W, 56], fill=(17, 19, 34))
    draw.line([(0, 56), (W, 56)], fill=(65, 72, 105), width=1)
    draw.text((24, 15), "SmartOMR 端到端深度学习答题卡阅卷实测报告", fill=(242, 244, 252), font=f_h1)
    lat_tot = result.latency_ms.get("total", 0.0)
    draw.text(
        (W - 430, 19),
        f"ID: {result.exam_id}  |  End-to-End: {lat_tot:.1f} ms",
        fill=(56, 189, 248),
        font=f_mono,
    )

    # ---- Panel 1 (Left): Original Phone Photo + Predicted 4-Corner Quad ----
    p1_size = 540
    p1_x, p1_y = 24, 96
    draw.text((p1_x, 70), "① 手机复杂拍摄原图 + CornerNet-DSNT 四角定位", fill=(167, 139, 250), font=f_h2)
    ph_disp = photo.resize((p1_size, p1_size), Image.Resampling.BILINEAR)
    p1_draw = ImageDraw.Draw(ph_disp)
    sx = p1_size / float(photo.size[0])
    sy = p1_size / float(photo.size[1])

    if gt_corners_px is not None:
        gt_pts = [(float(x * sx), float(y * sy)) for x, y in gt_corners_px]
        p1_draw.polygon(gt_pts, outline=(148, 163, 184), width=2)

    pred_pts = [(float(x * sx), float(y * sy)) for x, y in result.pred_corners_px]
    p1_draw.polygon(pred_pts, outline=(56, 189, 248), width=3)
    corner_names = ("TL", "TR", "BR", "BL")
    for (px, py), cn in zip(pred_pts, corner_names):
        p1_draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(139, 92, 246), outline=(255, 255, 255), width=2)
        p1_draw.text((px + 8, py - 8), cn, fill=(56, 189, 248), font=f_tiny)

    canvas.paste(ph_disp, (p1_x, p1_y))
    draw.rectangle([p1_x, p1_y, p1_x + p1_size, p1_y + p1_size], outline=(56, 189, 248), width=1)

    # Legend beneath Panel 1
    draw.text(
        (p1_x, p1_y + p1_size + 14),
        "图例：青色实线 = 模型预测 4 角点   |   灰色参考 = 真值角点",
        fill=(148, 160, 184),
        font=f_body,
    )
    ref_str = (
        f"角标精微对齐：已锁定（修正漂移 {result.rectify_info.get('fiducial_shift_px', 0.0):.1f} px）"
        if result.rectify_info.get("refined")
        else "角标精微对齐：未触发"
    )
    draw.text((p1_x, p1_y + p1_size + 40), ref_str, fill=(52, 211, 153), font=f_body)

    # ---- Panel 2 (Middle): Rectified Sheet + Color-Coded Grading Overlay ----
    rect_disp = result.rectified_sheet.copy()
    rdraw = ImageDraw.Draw(rect_disp)
    alert_items = {a.item_label for a in result.alerts}

    for b in LAYOUT:
        st = int(result.bubble_preds[b.index])
        x0 = int(round(b.cx - b.bw / 2 - 2))
        y0 = int(round(b.cy - b.bh / 2 - 2))
        x1 = int(round(b.cx + b.bw / 2 + 2))
        y1 = int(round(b.cy + b.bh / 2 + 2))

        item_lbl = f"ID-{b.group_idx + 1}" if b.region == "id" else f"Q{b.group_idx + 1:02d}"
        is_alert = item_lbl in alert_items

        if st == CLASS_ERASED:
            # Cyan box: safely rejected rubber-erased smudge!
            rdraw.rectangle([x0, y0, x1, y1], outline=(14, 165, 233), width=2)
        elif st == CLASS_CROSSED:
            # Violet box: safely rejected crossed-out mark!
            rdraw.rectangle([x0, y0, x1, y1], outline=(168, 85, 247), width=2)
        elif st == CLASS_FILLED:
            if is_alert:
                color = (245, 158, 11)  # Amber review alert
            elif b.region == "id":
                color = (16, 185, 129)  # Emerald valid ID
            elif answer_key is not None:
                color = (16, 185, 129) if b.option_idx == answer_key[b.group_idx] else (244, 63, 94)
            else:
                color = (16, 185, 129)
            rdraw.rectangle([x0, y0, x1, y1], outline=color, width=3)

        # If wrong MCQ, also outline true answer in dashed green/cyan hint
        if b.region == "mcq" and answer_key is not None:
            pred_ans = result.mcq_preds[b.group_idx]
            if pred_ans != answer_key[b.group_idx] and b.option_idx == answer_key[b.group_idx]:
                rdraw.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(52, 211, 153), width=2)

    p2_h = 696
    p2_w = int(round(p2_h * (CANONICAL_W / float(CANONICAL_H))))  # ~506 px
    p2_x, p2_y = 588, 96
    draw.text((p2_x, 70), "② 单应性拉正 + BubbleSE-Net 4类识别与自动判分", fill=(167, 139, 250), font=f_h2)
    rect_small = rect_disp.resize((p2_w, p2_h), Image.Resampling.BILINEAR)
    canvas.paste(rect_small, (p2_x, p2_y))
    draw.rectangle([p2_x, p2_y, p2_x + p2_w, p2_y + p2_h], outline=(139, 92, 246), width=1)

    # ---- Panel 3 (Right): Grading Metrics & Confidence Review Summary ----
    p3_x, p3_y, p3_w = 1118, 96, 378
    draw.text((p3_x, 70), "③ 自动阅卷结果与复核告警", fill=(167, 139, 250), font=f_h2)
    draw.rectangle([p3_x, p3_y, p3_x + p3_w, p3_y + p2_h], fill=(16, 18, 32), outline=(52, 58, 86), width=1)

    n_filled = int((result.bubble_preds == CLASS_FILLED).sum())
    n_erased = int((result.bubble_preds == CLASS_ERASED).sum())
    n_crossed = int((result.bubble_preds == CLASS_CROSSED).sum())

    y_cur = p3_y + 20
    draw.text((p3_x + 18, y_cur), f"准考证号：{result.exam_id}", fill=(248, 250, 252), font=f_h2)
    y_cur += 34
    if result.score is not None:
        acc_pct = 100.0 * result.score / float(result.max_score)
        draw.text(
            (p3_x + 18, y_cur),
            f"客观题得分：{result.score} / {result.max_score}  ({acc_pct:.1f}%)",
            fill=(52, 211, 153),
            font=f_h2,
        )
        y_cur += 38

    draw.line([(p3_x + 16, y_cur), (p3_x + p3_w - 16, y_cur)], fill=(48, 54, 78), width=1)
    y_cur += 16
    draw.text((p3_x + 18, y_cur), "240 填涂格 4 类识别统计：", fill=(148, 160, 184), font=f_body)
    y_cur += 26
    stats_lines = [
        (f"● 规范填涂 (Filled) ：{n_filled} 格", (52, 211, 153)),
        (f"● 橡皮擦痕拦截 (Erased) ：{n_erased} 格", (56, 189, 248)),
        (f"● 划叉作废拦截 (Crossed)：{n_crossed} 格", (192, 132, 252)),
        (f"● 待人工复核告警：{len(result.alerts)} 项", (251, 191, 36)),
    ]
    for txt, col in stats_lines:
        draw.text((p3_x + 22, y_cur), txt, fill=col, font=f_body)
        y_cur += 25

    y_cur += 8
    draw.line([(p3_x + 16, y_cur), (p3_x + p3_w - 16, y_cur)], fill=(48, 54, 78), width=1)
    y_cur += 16
    draw.text((p3_x + 18, y_cur), "单卷推理耗时分解：", fill=(148, 160, 184), font=f_body)
    y_cur += 24
    for label, key in [
        ("Stage 1 角点定位", "corner_det"),
        ("单应性拉正 + 240 ROI", "rectify_roi"),
        ("Stage 2 批量分类", "bubble_cls"),
        ("全流程端到端总计", "total"),
    ]:
        ms = result.latency_ms.get(key, 0.0)
        c = (56, 189, 248) if key == "total" else (203, 213, 225)
        draw.text((p3_x + 22, y_cur), f"{label:<16} {ms:6.2f} ms", fill=c, font=f_body)
        y_cur += 23

    y_cur += 10
    draw.line([(p3_x + 16, y_cur), (p3_x + p3_w - 16, y_cur)], fill=(48, 54, 78), width=1)
    y_cur += 16
    draw.text((p3_x + 18, y_cur), "复核告警队列（Confidence Review）：", fill=(251, 191, 36), font=f_body)
    y_cur += 26
    if not result.alerts:
        draw.text((p3_x + 22, y_cur), "√ 全卷高置信度通过，无需人工复核", fill=(52, 211, 153), font=f_body)
    else:
        for al in result.alerts[:9]:
            draw.text(
                (p3_x + 22, y_cur),
                f"[!] {al.item_label:<6} {al.reason:<16} ({al.confidence:.2f})",
                fill=(253, 230, 138),
                font=f_tiny,
            )
            y_cur += 21

    # Box color legend at bottom of Panel 3
    y_leg = p3_y + p2_h - 86
    draw.line([(p3_x + 16, y_leg - 10), (p3_x + p3_w - 16, y_leg - 10)], fill=(48, 54, 78), width=1)
    draw.text((p3_x + 18, y_leg), "绿框: 正确/有效   红框: 错题", fill=(148, 160, 184), font=f_body)
    draw.text((p3_x + 18, y_leg + 24), "青框: 擦痕已拦截  紫框: 划叉已拦截", fill=(148, 160, 184), font=f_body)
    draw.text((p3_x + 18, y_leg + 48), "黄框: 低置信度/多涂人工复核告警", fill=(251, 191, 36), font=f_body)

    return canvas
