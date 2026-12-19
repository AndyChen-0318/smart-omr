"""Physics-inspired synthetic exam answer sheet & complex mobile capture generator."""

from dataclasses import dataclass
from functools import lru_cache
import io
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .geometry import apply_homography_points, solve_homography, warp_perspective_pil
from .layout import (
    CANONICAL_CORNERS,
    CANONICAL_H,
    CANONICAL_W,
    CLASS_BLANK,
    CLASS_CROSSED,
    CLASS_ERASED,
    CLASS_FILLED,
    FIDUCIAL_CENTERS,
    FIDUCIAL_SIZE,
    ID_GROUPS,
    LAYOUT,
    MCQ_GROUPS,
    NUM_ID_DIGITS,
    NUM_QUESTIONS,
    OPTIONS,
    TOTAL_BUBBLES,
    BubbleSpec,
)

FONT_CANDIDATES_ZH = [
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]
FONT_CANDIDATES_EN = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\consola.ttf",
]


@lru_cache(maxsize=32)
def load_font(size: int, chinese: bool = False) -> ImageFont.FreeTypeFont:
    """Load available Windows TrueType font with graceful fallback."""
    cands = FONT_CANDIDATES_ZH if chinese else FONT_CANDIDATES_EN
    for path in cands:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


@lru_cache(maxsize=1)
def build_blank_template() -> Image.Image:
    """Render crisp canonical 640x880 blank standardized answer sheet template."""
    img = Image.new("RGB", (CANONICAL_W, CANONICAL_H), (247, 246, 242))
    draw = ImageDraw.Draw(img)

    # Subtle outer print frame
    draw.rectangle([16, 16, CANONICAL_W - 17, CANONICAL_H - 17], outline=(55, 60, 72), width=2)

    # 4 corner solid-black fiducial anchors
    half = FIDUCIAL_SIZE // 2
    for fx, fy in FIDUCIAL_CENTERS:
        draw.rectangle([fx - half, fy - half, fx + half, fy + half], fill=(15, 15, 18))

    # Header title & student metadata lines
    f_title = load_font(23, chinese=True)
    f_sub = load_font(12, chinese=True)
    f_sec = load_font(13, chinese=True)
    f_small = load_font(10, chinese=True)
    f_num = load_font(11, chinese=False)
    f_opt = load_font(9, chinese=False)

    draw.text((178, 28), "SmartOMR 标准化考试答题卡", fill=(22, 24, 30), font=f_title)
    draw.text(
        (82, 64),
        "姓名：__________   考场：______   座号：_____   请用 2B 铅笔规范填涂",
        fill=(58, 62, 72),
        font=f_sub,
    )
    draw.line([(56, 92), (CANONICAL_W - 56, 92)], fill=(90, 95, 108), width=1)

    # Left top box: Exam ID (8 digits x 0..9)
    draw.rectangle([62, 106, 366, 434], outline=(65, 70, 82), width=2)
    draw.rectangle([62, 106, 366, 132], fill=(232, 234, 240), outline=(65, 70, 82), width=1)
    draw.text((155, 111), "准 考 证 号 填 涂 区", fill=(28, 30, 38), font=f_sec)
    # Column header boxes for written digits
    for col in range(NUM_ID_DIGITS):
        cx = int(102 + col * 33)
        draw.rectangle([cx - 14, 135, cx + 14, 153], outline=(110, 115, 128), width=1)
        draw.text((cx - 4, 138), str(col + 1), fill=(130, 135, 148), font=f_opt)

    # Right top box: Instructions & visual fill guide (makes sheet genuinely realistic)
    draw.rectangle([382, 106, 586, 434], outline=(65, 70, 82), width=2)
    draw.rectangle([382, 106, 586, 132], fill=(232, 234, 240), outline=(65, 70, 82), width=1)
    draw.text((438, 111), "填 涂 规 范 说 明", fill=(28, 30, 38), font=f_sec)
    notes = [
        "1. 答题前请准确填涂8位准考证号。",
        "2. 客观题须使用2B铅笔涂满方框。",
        "3. 修改时请用橡皮擦净，勿留重痕。",
        "4. 切勿在框上划叉涂改或折叠卡片。",
        "5. 手机拍照阅卷请保留四角黑标。",
    ]
    for idx, line in enumerate(notes):
        draw.text((394, 148 + idx * 28), line, fill=(55, 60, 72), font=f_small)

    # Visual fill examples inside instruction box
    draw.line([(394, 298), (574, 298)], fill=(150, 155, 168), width=1)
    draw.text((396, 310), "正确填涂：", fill=(30, 34, 42), font=f_small)
    draw.rectangle([466, 311, 488, 324], fill=(25, 25, 28), outline=(25, 25, 28), width=1)
    draw.text((396, 342), "错误示范：", fill=(30, 34, 42), font=f_small)
    # Crossed / half / dot examples
    draw.rectangle([466, 343, 488, 356], outline=(55, 58, 66), width=1)
    draw.line([(465, 342), (489, 357)], fill=(45, 45, 50), width=2)
    draw.line([(489, 342), (465, 357)], fill=(45, 45, 50), width=2)
    draw.rectangle([498, 343, 520, 356], outline=(55, 58, 66), width=1)
    draw.line([(500, 354), (518, 345)], fill=(45, 45, 50), width=2)
    draw.rectangle([530, 343, 552, 356], outline=(55, 58, 66), width=1)
    draw.ellipse([538, 347, 544, 352], fill=(45, 45, 50))
    draw.text((396, 386), "条形码 / 缺考标记区", fill=(115, 120, 132), font=f_small)
    draw.rectangle([396, 404, 570, 422], outline=(145, 150, 162), width=1)

    # Bottom box: 40 MCQ Questions
    draw.rectangle([48, 448, 592, 816], outline=(65, 70, 82), width=2)
    draw.rectangle([48, 448, 592, 474], fill=(232, 234, 240), outline=(65, 70, 82), width=1)
    draw.text((222, 453), "客 观 选 择 题 区（1 - 40 题）", fill=(28, 30, 38), font=f_sec)

    # Column divider lines between the 4 question blocks
    for blk in range(1, 4):
        vx = int(48 + blk * 136)
        draw.line([(vx, 474), (vx, 816)], fill=(195, 200, 210), width=1)

    # Draw question numbers & all 240 bubble brackets
    for q in range(NUM_QUESTIONS):
        blk = q // 10
        row = q % 10
        x0 = 54 + blk * 136
        cy = 502 + row * 31
        draw.text((x0 + 2, cy - 6), f"{q + 1:02d}", fill=(38, 42, 52), font=f_num)

    # Row labels 0..9 on left of Exam ID grid
    for digit in range(10):
        cy = 168 + digit * 26
        draw.text((71, cy - 6), str(digit), fill=(68, 74, 86), font=f_num)

    for b in LAYOUT:
        x0 = int(round(b.cx - b.bw / 2))
        y0 = int(round(b.cy - b.bh / 2))
        x1 = int(round(b.cx + b.bw / 2))
        y1 = int(round(b.cy + b.bh / 2))
        # Classic Chinese OMR bracket style: [ A ] / [ 0 ]
        draw.rectangle([x0, y0, x1, y1], outline=(115, 120, 132), width=1)
        # Subtle inner white clear of top/bottom center to resemble [A] brackets
        draw.line([(x0 + 4, y0), (x1 - 4, y0)], fill=(215, 218, 224), width=1)
        draw.line([(x0 + 4, y1), (x1 - 4, y1)], fill=(215, 218, 224), width=1)
        draw.text((int(b.cx - 3), int(b.cy - 5)), b.label, fill=(108, 114, 128), font=f_opt)

    return img


@dataclass
class SheetGroundTruth:
    """Complete ground-truth labels for a generated exam sheet."""

    exam_id: str                       # 8-char string e.g. "20260418"
    mcq_answers: List[int]             # length 40: 0..3 for A..D, -1 for blank, -2 for multi-mark
    bubble_states: np.ndarray          # (240,) int64 in {0, 1, 2, 3}
    tier: str                          # "clean" | "normal" | "hard"
    corners_px: np.ndarray             # (4, 2) float32 sheet outer corners in captured photo
    photo_w: int
    photo_h: int


def _draw_filled_bubble(
    arr: np.ndarray, b: BubbleSpec, rng: np.random.Generator, tier: str
) -> None:
    """Render realistic 2B pencil graphite fill (standard, light, or slightly off-center)."""
    h, w, _ = arr.shape
    cx = b.cx + rng.uniform(-1.3, 1.3)
    cy = b.cy + rng.uniform(-0.9, 0.9)
    # In hard mode include more light-pressure fills & partial fills
    light_prob = 0.42 if tier == "hard" else (0.22 if tier == "normal" else 0.08)
    is_light = rng.random() < light_prob

    rw = (b.bw / 2.0) * rng.uniform(0.76, 1.06)
    rh = (b.bh / 2.0) * rng.uniform(0.74, 1.06)
    x0 = max(0, int(math.floor(cx - rw - 2)))
    x1 = min(w, int(math.ceil(cx + rw + 2)))
    y0 = max(0, int(math.floor(cy - rh - 2)))
    y1 = min(h, int(math.ceil(cy + rh + 2)))

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = (xx - cx) / max(rw, 1.0)
    dy = (yy - cy) / max(rh, 1.0)
    # Superellipse shape (rounded rectangular pencil fill)
    dist = (np.abs(dx) ** 3.2 + np.abs(dy) ** 3.2) ** (1.0 / 3.2)
    mask = np.clip((1.08 - dist) / 0.25, 0.0, 1.0)

    # Layered horizontal pencil stroke texture
    stroke_freq = rng.uniform(1.6, 2.8)
    stroke_phase = rng.uniform(0, 2 * math.pi)
    stroke_tex = 0.82 + 0.18 * np.sin(yy * stroke_freq + stroke_phase)
    grain = rng.normal(1.0, 0.11, size=mask.shape)
    pressure = rng.uniform(0.46, 0.66) if is_light else rng.uniform(0.72, 0.94)
    alpha = np.clip(mask * stroke_tex * grain * pressure, 0.0, 0.95)

    # Graphite tone (dark cool gray)
    graphite = rng.uniform(18.0, 48.0) if not is_light else rng.uniform(42.0, 82.0)
    arr[y0:y1, x0:x1] = arr[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + graphite * alpha[..., None]


def _draw_erased_bubble(
    arr: np.ndarray, b: BubbleSpec, rng: np.random.Generator, tier: str
) -> None:
    """Render realistic rubber-erased smudge residue (soft gray halo + broken streaks)."""
    h, w, _ = arr.shape
    cx = b.cx + rng.uniform(-2.0, 2.0)
    cy = b.cy + rng.uniform(-1.5, 1.5)
    # Eraser smudge extends well outside bubble boundary with soft blurred halo
    rw = (b.bw / 2.0) * rng.uniform(1.15, 1.55)
    rh = (b.bh / 2.0) * rng.uniform(1.25, 1.75)
    x0 = max(0, int(math.floor(cx - rw - 4)))
    x1 = min(w, int(math.ceil(cx + rw + 4)))
    y0 = max(0, int(math.floor(cy - rh - 4)))
    y1 = min(h, int(math.ceil(cy + rh + 4)))

    yy, xx = np.mgrid[y0:y1, x0:x1]
    angle = rng.uniform(-0.6, 0.6)
    ux = (xx - cx) * math.cos(angle) + (yy - cy) * math.sin(angle)
    uy = -(xx - cx) * math.sin(angle) + (yy - cy) * math.cos(angle)
    halo = np.exp(-0.5 * ((ux / max(rw * 0.72, 1.0)) ** 2 + (uy / max(rh * 0.68, 1.0)) ** 2))

    # Diagonal rubber wipe streaks (characteristic erased smear!)
    wipe_freq = rng.uniform(0.9, 1.8)
    wipe = 0.65 + 0.35 * np.sin(uy * wipe_freq + rng.uniform(0, 6.28))
    # Broken patchy residual graphite specks inside the inner box
    inner = (np.abs(xx - b.cx) < b.bw * 0.52) & (np.abs(yy - b.cy) < b.bh * 0.52)
    speck = (rng.random(size=halo.shape) < rng.uniform(0.25, 0.55)).astype(np.float32) * inner

    # In hard mode make erased smudges heavier so they overlap light fills in mean brightness!
    smudge_strength = rng.uniform(0.28, 0.52) if tier == "hard" else rng.uniform(0.20, 0.40)
    alpha = np.clip(halo * wipe * smudge_strength + speck * rng.uniform(0.10, 0.25), 0.0, 0.62)
    smudge_gray = rng.uniform(88.0, 138.0)
    arr[y0:y1, x0:x1] = arr[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + smudge_gray * alpha[..., None]


def _draw_crossed_bubble(
    arr: np.ndarray, b: BubbleSpec, rng: np.random.Generator, tier: str
) -> None:
    """Render a crossed-out / X-cancelled bubble (often over a partial/full fill)."""
    # 70% of crossed-out marks were first filled/partially filled and then cancelled with X or //
    if rng.random() < 0.72:
        _draw_filled_bubble(arr, b, rng, tier="hard")

    h, w, _ = arr.shape
    cx, cy = b.cx, b.cy
    # Extended crossing strokes extending cleanly past bubble corners without hitting neighbor rows
    ext_x = b.bw * rng.uniform(0.56, 0.76)
    ext_y = b.bh * rng.uniform(0.62, 0.84)
    x0 = max(0, int(math.floor(cx - ext_x - 3)))
    x1 = min(w, int(math.ceil(cx + ext_x + 3)))
    y0 = max(0, int(math.floor(cy - ext_y - 3)))
    y1 = min(h, int(math.ceil(cy + ext_y + 3)))

    yy, xx = np.mgrid[y0:y1, x0:x1]
    thickness = rng.uniform(1.3, 2.2)

    # Stroke 1: TL -> BR
    p1 = (cx - ext_x + rng.uniform(-1.5, 1.5), cy - ext_y + rng.uniform(-1.2, 1.2))
    p2 = (cx + ext_x + rng.uniform(-1.5, 1.5), cy + ext_y + rng.uniform(-1.2, 1.2))
    # Stroke 2: TR -> BL (X mark) or parallel second slash (//)
    is_x = rng.random() < 0.80
    if is_x:
        p3 = (cx + ext_x + rng.uniform(-1.5, 1.5), cy - ext_y + rng.uniform(-1.2, 1.2))
        p4 = (cx - ext_x + rng.uniform(-1.5, 1.5), cy + ext_y + rng.uniform(-1.2, 1.2))
    else:
        shift = rng.uniform(3.5, 5.5)
        p3 = (p1[0] + shift, p1[1])
        p4 = (p2[0] + shift, p2[1])

    def seg_dist(ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        wx, wy = xx - ax, yy - ay
        t = np.clip((wx * vx + wy * vy) / max(vx * vx + vy * vy, 1e-6), 0.0, 1.0)
        return np.hypot(wx - t * vx, wy - t * vy)

    d = np.minimum(seg_dist(*p1, *p2), seg_dist(*p3, *p4))
    alpha = np.clip((thickness - d) / 0.85, 0.0, 1.0) * rng.uniform(0.78, 0.96)
    ink = rng.uniform(14.0, 42.0)
    arr[y0:y1, x0:x1] = arr[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + ink * alpha[..., None]


def generate_canonical_sheet(
    rng: np.random.Generator,
    tier: str = "normal",
    exam_id: Optional[str] = None,
    mcq_answers: Optional[List[int]] = None,
) -> Tuple[Image.Image, str, List[int], np.ndarray]:
    """Generate a marked canonical 640x880 exam sheet with realistic 4-class bubble marks."""
    base = build_blank_template()
    arr = np.asarray(base, dtype=np.float32).copy()

    # Slight paper tint variation
    tint = rng.uniform(-8.0, 5.0, size=(1, 1, 3))
    arr = np.clip(arr + tint, 0.0, 255.0)

    if exam_id is None:
        digits = rng.integers(0, 10, size=NUM_ID_DIGITS)
        exam_id = "".join(str(int(d)) for d in digits)

    if mcq_answers is None:
        mcq_answers = []
        for _ in range(NUM_QUESTIONS):
            r = rng.random()
            if r < 0.04:
                mcq_answers.append(-1)  # intentionally left blank
            elif r < 0.07:
                mcq_answers.append(-2)  # multi-marked invalid
            else:
                mcq_answers.append(int(rng.integers(0, 4)))

    states = np.full((TOTAL_BUBBLES,), CLASS_BLANK, dtype=np.int64)

    # Probabilities of tricky erased / crossed marks on non-selected bubbles
    if tier == "clean":
        p_erase, p_cross = 0.015, 0.010
    elif tier == "normal":
        p_erase, p_cross = 0.055, 0.035
    else:  # hard stress test
        p_erase, p_cross = 0.14, 0.09

    # Mark Exam ID bubbles
    for col in range(NUM_ID_DIGITS):
        true_d = int(exam_id[col])
        group = ID_GROUPS[col]
        for b in group:
            if b.option_idx == true_d:
                states[b.index] = CLASS_FILLED
            else:
                r = rng.random()
                if r < p_erase * 0.45:
                    states[b.index] = CLASS_ERASED
                elif r < (p_erase + p_cross) * 0.45:
                    states[b.index] = CLASS_CROSSED

    # Mark MCQ bubbles
    for q in range(NUM_QUESTIONS):
        ans = mcq_answers[q]
        group = MCQ_GROUPS[q]
        if ans == -2:
            picks = rng.choice(4, size=2, replace=False)
            for p_idx in picks:
                states[group[int(p_idx)].index] = CLASS_FILLED
        elif ans >= 0:
            states[group[ans].index] = CLASS_FILLED

        for b in group:
            if states[b.index] != CLASS_BLANK:
                continue
            r = rng.random()
            if r < p_erase:
                states[b.index] = CLASS_ERASED
            elif r < p_erase + p_cross:
                states[b.index] = CLASS_CROSSED

    # Draw marks onto canonical sheet
    for b in LAYOUT:
        st = int(states[b.index])
        if st == CLASS_FILLED:
            _draw_filled_bubble(arr, b, rng, tier=tier)
        elif st == CLASS_ERASED:
            _draw_erased_bubble(arr, b, rng, tier=tier)
        elif st == CLASS_CROSSED:
            _draw_crossed_bubble(arr, b, rng, tier=tier)

    # Also write the exam_id digits into the top header boxes for realism
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    f_hand = load_font(12, chinese=False)
    for col, ch in enumerate(exam_id):
        cx = int(102 + col * 33 + rng.uniform(-2, 2))
        cy = int(138 + rng.uniform(-1, 1))
        draw.text((cx - 4, cy), ch, fill=(32, 34, 42), font=f_hand)

    return img, exam_id, mcq_answers, states


def _generate_desk_background(rng: np.random.Generator, size: int) -> np.ndarray:
    """Procedurally generate realistic cluttered desk surfaces (wood, dark mat, linen)."""
    style = int(rng.integers(0, 3))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    if style == 0:
        # Warm wood desk grain
        base = np.array([rng.uniform(95, 165), rng.uniform(68, 125), rng.uniform(45, 88)], dtype=np.float32)
        grain = 12.0 * np.sin(yy * rng.uniform(0.08, 0.22) + 3.0 * np.sin(xx * 0.015))
        bg = base[None, None, :] + grain[..., None]
    elif style == 1:
        # Dark matte desk pad / slate
        val = rng.uniform(32, 78)
        bg = np.full((size, size, 3), val, dtype=np.float32)
        bg += rng.uniform(-8, 10, size=(1, 1, 3))
        # Subtle grid or fabric weave
        weave = 4.5 * (np.sin(xx * 0.6) * np.sin(yy * 0.6))
        bg += weave[..., None]
    else:
        # Neutral cluttered gray-beige desk with a notebook/pen bar near border
        base = np.array([rng.uniform(110, 160), rng.uniform(108, 156), rng.uniform(100, 148)], dtype=np.float32)
        bg = np.broadcast_to(base, (size, size, 3)).copy()

    # Add random distractor shapes (notebook corner, ruler/pen bar) near edges
    bg_img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(bg_img)
    for _ in range(int(rng.integers(1, 4))):
        c = tuple(int(v) for v in rng.integers(30, 190, size=3))
        x0 = int(rng.integers(-40, size))
        y0 = int(rng.integers(-40, size))
        x1 = x0 + int(rng.integers(60, 220))
        y1 = y0 + int(rng.integers(18, 90))
        draw.rectangle([x0, y0, x1, y1], fill=c)

    arr = np.asarray(bg_img, dtype=np.float32)
    arr += rng.normal(0.0, 5.5, size=arr.shape)
    return np.clip(arr, 0.0, 255.0)


def _sample_sheet_quad(rng: np.random.Generator, photo_size: int, tier: str) -> np.ndarray:
    """Sample realistic 4 outer corners (TL, TR, BR, BL) inside photo_size x photo_size."""
    aspect = CANONICAL_W / float(CANONICAL_H)  # ~0.727
    if tier == "clean":
        h_frac = rng.uniform(0.84, 0.90)
        rot_deg = rng.uniform(-3.0, 3.0)
        jitter = 0.012
        shift_lim = 0.025
    elif tier == "normal":
        h_frac = rng.uniform(0.68, 0.84)
        rot_deg = rng.uniform(-16.0, 16.0)
        jitter = 0.045
        shift_lim = 0.075
    else:  # hard: strong tilt, scale & keystone perspective
        h_frac = rng.uniform(0.56, 0.82)
        rot_deg = rng.uniform(-26.0, 26.0)
        jitter = 0.075
        shift_lim = 0.095

    half_h = 0.5 * h_frac * photo_size
    half_w = half_h * aspect
    base = np.array(
        [[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]],
        dtype=np.float64,
    )

    # Keystone perspective tilt (top narrower than bottom or left/right tilt)
    k_top = rng.uniform(-jitter, jitter) * photo_size
    k_side = rng.uniform(-jitter, jitter) * photo_size
    base[0, 0] += k_top
    base[1, 0] -= k_top
    base[1, 1] += k_side
    base[2, 1] -= k_side
    base += rng.uniform(-jitter * 0.5, jitter * 0.5, size=(4, 2)) * photo_size

    # Rotation
    rad = math.radians(rot_deg)
    R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    pts = base @ R.T

    # Center + translation
    cx = photo_size * (0.5 + rng.uniform(-shift_lim, shift_lim))
    cy = photo_size * (0.5 + rng.uniform(-shift_lim, shift_lim))
    pts[:, 0] += cx
    pts[:, 1] += cy

    # Keep all 4 corners strictly inside [12, photo_size - 13]
    margin = 14.0
    min_x, max_x = pts[:, 0].min(), pts[:, 0].max()
    min_y, max_y = pts[:, 1].min(), pts[:, 1].max()
    if min_x < margin:
        pts[:, 0] += margin - min_x
    if max_x > photo_size - margin:
        pts[:, 0] -= max_x - (photo_size - margin)
    if min_y < margin:
        pts[:, 1] += margin - min_y
    if max_y > photo_size - margin:
        pts[:, 1] -= max_y - (photo_size - margin)
    pts = np.clip(pts, margin, photo_size - margin)
    return pts.astype(np.float32)


def render_captured_photo(
    rng: np.random.Generator,
    tier: str = "normal",
    photo_size: int = 768,
    exam_id: Optional[str] = None,
    mcq_answers: Optional[List[int]] = None,
) -> Tuple[Image.Image, SheetGroundTruth, Image.Image]:
    """Generate full end-to-end synthetic mobile exam photo + ground truth + clean canonical sheet."""
    canon_img, eid, answers, states = generate_canonical_sheet(
        rng, tier=tier, exam_id=exam_id, mcq_answers=mcq_answers
    )
    quad = _sample_sheet_quad(rng, photo_size=photo_size, tier=tier)
    src_outer = np.array(CANONICAL_CORNERS, dtype=np.float64)

    # Warp sheet + alpha mask onto desk background
    warped_sheet = warp_perspective_pil(
        canon_img, src_corners=src_outer, dst_corners=quad.astype(np.float64), out_size=(photo_size, photo_size)
    )
    mask_white = Image.new("L", (CANONICAL_W, CANONICAL_H), 255)
    warped_mask = warp_perspective_pil(
        mask_white, src_corners=src_outer, dst_corners=quad.astype(np.float64), out_size=(photo_size, photo_size)
    )

    bg_arr = _generate_desk_background(rng, size=photo_size)
    sheet_arr = np.asarray(warped_sheet, dtype=np.float32)
    mask_arr = np.asarray(warped_mask, dtype=np.float32) / 255.0

    # Paper drop shadow beneath the sheet
    shadow_mask = warped_mask.filter(ImageFilter.GaussianBlur(radius=6))
    sh_arr = np.roll(np.asarray(shadow_mask, dtype=np.float32) / 255.0, shift=(5, 5), axis=(0, 1))
    bg_arr = bg_arr * (1.0 - 0.38 * sh_arr[..., None])

    comp = bg_arr * (1.0 - mask_arr[..., None]) + sheet_arr * mask_arr[..., None]

    # Physical lighting, cast shadows, paper crease, blur & camera noise
    yy, xx = np.mgrid[0:photo_size, 0:photo_size].astype(np.float32) / float(photo_size)
    if tier != "clean":
        # 1. Directional illumination gradient
        gx = rng.uniform(-0.34, 0.34) if tier == "hard" else rng.uniform(-0.18, 0.18)
        gy = rng.uniform(-0.34, 0.34) if tier == "hard" else rng.uniform(-0.18, 0.18)
        illum = np.clip(1.0 + gx * (xx - 0.5) + gy * (yy - 0.5), 0.52, 1.18)
        comp = comp * illum[..., None]

        # 2. Cast phone / hand shadow band across the sheet
        shadow_prob = 0.85 if tier == "hard" else 0.40
        if rng.random() < shadow_prob:
            ang = rng.uniform(0, 2 * math.pi)
            proj = (xx - 0.5) * math.cos(ang) + (yy - 0.5) * math.sin(ang)
            edge = rng.uniform(-0.18, 0.18)
            soft = rng.uniform(0.03, 0.08)
            sh_band = 1.0 / (1.0 + np.exp(-(proj - edge) / soft))
            darken = rng.uniform(0.28, 0.48) if tier == "hard" else rng.uniform(0.14, 0.28)
            comp = comp * (1.0 - darken * sh_band[..., None])

        # 3. Paper fold crease line across middle of sheet
        if rng.random() < (0.55 if tier == "hard" else 0.20):
            fold_y = rng.uniform(0.35, 0.65)
            crease = np.exp(-((yy - fold_y) / 0.012) ** 2) * rng.uniform(0.08, 0.18)
            comp = comp * (1.0 - crease[..., None] * mask_arr[..., None])

        # 4. Warm / cool color temperature shift + ISO sensor noise
        wb = rng.uniform(0.92, 1.08, size=(1, 1, 3))
        noise_std = rng.uniform(4.5, 9.5) if tier == "hard" else rng.uniform(2.0, 5.0)
        comp = comp * wb + rng.normal(0.0, noise_std, size=comp.shape)

    photo = Image.fromarray(np.clip(comp, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if tier != "clean" and rng.random() < (0.65 if tier == "hard" else 0.30):
        photo = photo.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1 if tier == "hard" else 0.7)))

    # Realistic JPEG compression artifacts
    if tier != "clean":
        buf = io.BytesIO()
        q = int(rng.integers(58, 84) if tier == "hard" else rng.integers(75, 92))
        photo.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        photo = Image.open(buf).convert("RGB")

    gt = SheetGroundTruth(
        exam_id=eid,
        mcq_answers=answers,
        bubble_states=states,
        tier=tier,
        corners_px=quad,
        photo_w=photo_size,
        photo_h=photo_size,
    )
    return photo, gt, canon_img
