"""Canonical answer sheet layout specification (640x880)."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

CANONICAL_W = 640
CANONICAL_H = 880

# 4 outer corners of canonical sheet (TL, TR, BR, BL)
CANONICAL_CORNERS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),
    (float(CANONICAL_W - 1), 0.0),
    (float(CANONICAL_W - 1), float(CANONICAL_H - 1)),
    (0.0, float(CANONICAL_H - 1)),
)

# 4 corner solid-black fiducial anchors (22x22 px squares)
FIDUCIAL_SIZE = 22
FIDUCIAL_CENTERS: Tuple[Tuple[float, float], ...] = (
    (34.0, 34.0),
    (606.0, 34.0),
    (606.0, 846.0),
    (34.0, 846.0),
)

# Bubble patch size fed into BubbleSE-Net (H=32, W=48 includes local context margin)
PATCH_H = 32
PATCH_W = 48

# 4-class bubble state vocabulary
BUBBLE_CLASSES = ("Blank", "Filled", "Erased", "Crossed")
BUBBLE_CLASSES_ZH = ("空白未涂", "规范填涂", "橡皮擦痕", "划叉作废")
CLASS_BLANK = 0
CLASS_FILLED = 1
CLASS_ERASED = 2
CLASS_CROSSED = 3

OPTIONS = ("A", "B", "C", "D")
NUM_ID_DIGITS = 8
NUM_QUESTIONS = 40
TOTAL_BUBBLES = NUM_ID_DIGITS * 10 + NUM_QUESTIONS * 4  # 80 + 160 = 240


@dataclass(frozen=True)
class BubbleSpec:
    """Single bubble geometric & semantic specification."""

    index: int
    region: str          # "id" or "mcq"
    group_idx: int       # 0..7 for id col, 0..39 for question idx
    option_idx: int      # 0..9 for id digit, 0..3 for A/B/C/D
    label: str           # e.g. "0".."9" or "A".."D"
    cx: float
    cy: float
    bw: int
    bh: int


def build_layout() -> List[BubbleSpec]:
    """Return deterministic ordered list of all 240 bubbles on the canonical sheet."""
    specs: List[BubbleSpec] = []
    idx = 0

    # Region 1: 8-digit Exam ID (columns 0..7, digits 0..9)
    for col in range(NUM_ID_DIGITS):
        cx = 102.0 + col * 33.0
        for digit in range(10):
            cy = 168.0 + digit * 26.0
            specs.append(
                BubbleSpec(
                    index=idx,
                    region="id",
                    group_idx=col,
                    option_idx=digit,
                    label=str(digit),
                    cx=cx,
                    cy=cy,
                    bw=20,
                    bh=13,
                )
            )
            idx += 1

    # Region 2: 40 MCQ questions (4 blocks x 10 rows x 4 options A/B/C/D)
    for q in range(NUM_QUESTIONS):
        blk = q // 10
        row = q % 10
        block_x0 = 54.0 + blk * 136.0
        cy = 502.0 + row * 31.0
        for opt_idx, opt_lbl in enumerate(OPTIONS):
            cx = block_x0 + 36.0 + opt_idx * 27.0
            specs.append(
                BubbleSpec(
                    index=idx,
                    region="mcq",
                    group_idx=q,
                    option_idx=opt_idx,
                    label=opt_lbl,
                    cx=cx,
                    cy=cy,
                    bw=20,
                    bh=13,
                )
            )
            idx += 1

    return specs


LAYOUT: List[BubbleSpec] = build_layout()

# Pre-indexed group lookup for fast scoring
ID_GROUPS: Dict[int, List[BubbleSpec]] = {
    col: [b for b in LAYOUT if b.region == "id" and b.group_idx == col]
    for col in range(NUM_ID_DIGITS)
}
MCQ_GROUPS: Dict[int, List[BubbleSpec]] = {
    q: [b for b in LAYOUT if b.region == "mcq" and b.group_idx == q]
    for q in range(NUM_QUESTIONS)
}
