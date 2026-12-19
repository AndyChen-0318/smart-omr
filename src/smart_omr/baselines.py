"""Traditional OMR thresholding baselines for fair ablation comparison."""

from typing import Tuple

import numpy as np

from .layout import CLASS_BLANK, CLASS_FILLED, PATCH_H, PATCH_W


def _otsu_threshold(gray_u8: np.ndarray) -> float:
    """Compute classic global Otsu binarization threshold in [0, 1]."""
    hist, _ = np.histogram(gray_u8.ravel(), bins=256, range=(0, 256))
    total = float(gray_u8.size)
    if total == 0:
        return 0.5
    prob = hist.astype(np.float64) / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256, dtype=np.float64))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    sigma_b2 = np.zeros(256, dtype=np.float64)
    sigma_b2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]
    return float(np.argmax(sigma_b2)) / 255.0


def predict_global_otsu(
    patches: np.ndarray,
    fill_ratio_thr: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline 1: Classic Global Otsu threshold on rectified sheet patches.

    Args:
        patches: (N, 32, 48) float32 in [0, 1] from a single sheet.

    Returns:
        preds: (N,) int64 in {0 (Blank), 1 (Filled)}.
        scores: (N,) float32 dark pixel ratio inside the bubble core.
    """
    sheet_u8 = np.clip(patches * 255.0, 0, 255).astype(np.uint8)
    thr = _otsu_threshold(sheet_u8)

    # Inner core corresponding to the 20x13 bubble bracket inside 32x48 patch
    cy, cx = PATCH_H // 2, PATCH_W // 2
    core = patches[:, cy - 6 : cy + 6, cx - 9 : cx + 9]
    dark_ratio = (core < thr).mean(axis=(1, 2)).astype(np.float32)
    preds = np.where(dark_ratio >= fill_ratio_thr, CLASS_FILLED, CLASS_BLANK).astype(np.int64)
    return preds, dark_ratio


def predict_adaptive_local_threshold(
    patches: np.ndarray,
    delta_thr: float = 0.22,
) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline 2: Improved illumination-normalized local background subtraction OMR.

    Defeats cast shadows & lighting gradients, but cannot distinguish heavy eraser
    smudges or crossed-out marks from true fills based on mean intensity alone.
    """
    cy, cx = PATCH_H // 2, PATCH_W // 2
    core = patches[:, cy - 6 : cy + 6, cx - 9 : cx + 9]

    # Surrounding 4px local paper border per bubble
    top = patches[:, :4, :].reshape(len(patches), -1)
    bot = patches[:, -4:, :].reshape(len(patches), -1)
    left = patches[:, 4:-4, :5].reshape(len(patches), -1)
    right = patches[:, 4:-4, -5:].reshape(len(patches), -1)
    border = np.concatenate([top, bot, left, right], axis=1)
    bg_med = np.median(border, axis=1)

    core_mean = core.mean(axis=(1, 2))
    darkness_drop = (bg_med - core_mean).astype(np.float32)
    preds = np.where(darkness_drop >= delta_thr, CLASS_FILLED, CLASS_BLANK).astype(np.int64)
    return preds, darkness_drop
