"""Pure NumPy/PyTorch projective geometry: DLT Homography, warping & fiducial refinement."""

from typing import Optional, Tuple

import numpy as np
from PIL import Image

from .layout import (
    CANONICAL_CORNERS,
    CANONICAL_H,
    CANONICAL_W,
    FIDUCIAL_CENTERS,
    FIDUCIAL_SIZE,
    PATCH_H,
    PATCH_W,
    BubbleSpec,
)


def solve_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Solve 3x3 projective homography H such that dst ~ H @ src via Direct Linear Transform.

    Args:
        src_pts: (4, 2) float64 array of source (x, y) coordinates.
        dst_pts: (4, 2) float64 array of destination (x, y) coordinates.

    Returns:
        H: (3, 3) float64 homography matrix normalized with H[2, 2] = 1.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("src_pts and dst_pts must both have shape (4, 2)")

    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros((8,), dtype=np.float64)
    for i in range(4):
        x, y = src[i]
        u, v = dst[i]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        b[2 * i] = u
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b[2 * i + 1] = v

    h = np.linalg.solve(A, b)
    H = np.array(
        [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]],
        dtype=np.float64,
    )
    return H


def apply_homography_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Transform (N, 2) 2D points using 3x3 homography H."""
    p = np.asarray(pts, dtype=np.float64)
    ones = np.ones((p.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([p, ones], axis=1) @ H.T
    return hom[:, :2] / np.clip(hom[:, 2:3], 1e-9, None)


def warp_perspective_pil(
    img: Image.Image,
    src_corners: np.ndarray,
    dst_corners: np.ndarray,
    out_size: Tuple[int, int],
    resample: int = Image.Resampling.BILINEAR,
) -> Image.Image:
    """Warp PIL image from src_corners to dst_corners using inverse homography.

    PIL's Image.transform(PERSPECTIVE, coeffs) expects coefficients mapping
    destination (u, v) -> source (x, y), i.e., H_inv = solve_homography(dst, src).
    """
    H_inv = solve_homography(dst_corners, src_corners)
    coeffs = (
        H_inv[0, 0], H_inv[0, 1], H_inv[0, 2],
        H_inv[1, 0], H_inv[1, 1], H_inv[1, 2],
        H_inv[2, 0], H_inv[2, 1],
    )
    return img.transform(out_size, Image.Transform.PERSPECTIVE, coeffs, resample=resample)


def rectify_sheet(
    photo: Image.Image,
    pred_corners_px: np.ndarray,
    refine_fiducials: bool = True,
) -> Tuple[Image.Image, dict]:
    """Rectify captured exam photo into canonical 640x880 sheet.

    Stage A (Coarse): DLT homography from CornerNet predicted outer corners.
    Stage B (Fine): Padded coarse warp (+36px margin) + dark-core/bright-ring
                    fiducial matched filter to lock all 4 corner black squares
                    to sub-pixel accuracy, eliminating residual coarse drift.
    """
    src_c = np.asarray(pred_corners_px, dtype=np.float64)
    dst_outer = np.array(CANONICAL_CORNERS, dtype=np.float64)

    info = {"refined": False, "fiducial_shift_px": 0.0}
    if refine_fiducials:
        pad = 56.0
        padded_dst = dst_outer + pad
        padded_coarse = warp_perspective_pil(
            photo,
            src_corners=src_c,
            dst_corners=padded_dst,
            out_size=(CANONICAL_W + int(2 * pad), CANONICAL_H + int(2 * pad)),
        )
        refined_img, shift_px, ok = refine_with_fiducials(padded_coarse, pad=int(pad))
        if ok:
            info["refined"] = True
            info["fiducial_shift_px"] = float(shift_px)
            return refined_img, info

    coarse = warp_perspective_pil(
        photo,
        src_corners=src_c,
        dst_corners=dst_outer,
        out_size=(CANONICAL_W, CANONICAL_H),
    )
    return coarse, info


def refine_with_fiducials(
    padded_sheet: Image.Image,
    pad: int = 56,
    search_radius: int = 46,
) -> Tuple[Image.Image, float, bool]:
    """Locate the 4 corner 22x22 black fiducial squares via dark-core / bright-ring contrast filter."""
    gray = np.asarray(padded_sheet.convert("L"), dtype=np.float32)
    h, w = gray.shape
    expected = np.array(FIDUCIAL_CENTERS, dtype=np.float64)
    detected = []

    k_in = FIDUCIAL_SIZE          # 22x22 solid dark core
    k_out = FIDUCIAL_SIZE + 8     # 30x30 outer square (4px white paper ring inside margin)
    ring_area = float(k_out * k_out - k_in * k_in)
    core_area = float(k_in * k_in)

    def box_sum(arr: np.ndarray, k: int) -> np.ndarray:
        ps = np.pad(arr, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
        return ps[k:, k:] - ps[:-k, k:] - ps[k:, :-k] + ps[:-k, :-k]

    for ex, ey in expected:
        px_ex = ex + pad
        px_ey = ey + pad
        half_out = k_out // 2
        x0 = max(0, int(px_ex - search_radius - half_out))
        x1 = min(w, int(px_ex + search_radius + half_out))
        y0 = max(0, int(px_ey - search_radius - half_out))
        y1 = min(h, int(px_ey + search_radius + half_out))
        win = gray[y0:y1, x0:x1]
        if win.shape[0] <= k_out + 2 or win.shape[1] <= k_out + 2:
            return padded_sheet, 0.0, False

        sum_out = box_sum(win, k_out)
        margin_in = (k_out - k_in) // 2
        inner_view = win[margin_in : win.shape[0] - margin_in, margin_in : win.shape[1] - margin_in]
        sum_in = box_sum(inner_view, k_in)

        mean_in = sum_in / core_area
        mean_ring = (sum_out - sum_in) / ring_area
        # High response ONLY when a 22x22 dark square is surrounded by brighter white paper
        contrast = mean_ring - mean_in
        best_flat = int(np.argmax(contrast))
        best_contrast = float(contrast.flat[best_flat])
        if best_contrast < 32.0:
            return padded_sheet, 0.0, False

        by, bx = divmod(best_flat, contrast.shape[1])
        # Intensity-weighted centroid of dark pixels inside the winning core box
        core_patch = inner_view[by : by + k_in, bx : bx + k_in]
        thr = float(mean_in.flat[best_flat] + 0.45 * best_contrast)
        weights = np.clip(thr - core_patch, 0.0, None)
        mass = float(weights.sum())
        if mass < 10.0:
            return padded_sheet, 0.0, False
        yy, xx = np.mgrid[0:k_in, 0:k_in]
        cx_loc = float((xx * weights).sum() / mass)
        cy_loc = float((yy * weights).sum() / mass)
        detected.append((x0 + margin_in + bx + cx_loc, y0 + margin_in + by + cy_loc))

    det_arr = np.array(detected, dtype=np.float64)
    exp_padded = expected + pad
    shifts = np.linalg.norm(det_arr - exp_padded, axis=1)
    if float(shifts.max()) > search_radius + 8.0:
        return padded_sheet, 0.0, False

    refined = warp_perspective_pil(
        padded_sheet,
        src_corners=det_arr,
        dst_corners=expected,
        out_size=(CANONICAL_W, CANONICAL_H),
    )
    return refined, float(shifts.mean()), True


def extract_bubble_patches(
    sheet: Image.Image,
    layout: list,
    patch_h: int = PATCH_H,
    patch_w: int = PATCH_W,
) -> np.ndarray:
    """Extract all 240 grayscale bubble ROI patches as (N, patch_h, patch_w) float32 in [0, 1]."""
    gray = np.asarray(sheet.convert("L"), dtype=np.float32) / 255.0
    h, w = gray.shape
    pad_y = patch_h // 2 + 2
    pad_x = patch_w // 2 + 2
    padded = np.pad(gray, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")

    patches = np.empty((len(layout), patch_h, patch_w), dtype=np.float32)
    half_h = patch_h // 2
    half_w = patch_w // 2
    for i, b in enumerate(layout):
        cy = int(round(b.cy)) + pad_y
        cx = int(round(b.cx)) + pad_x
        patches[i] = padded[cy - half_h : cy + (patch_h - half_h), cx - half_w : cx + (patch_w - half_w)]
    return patches


def polygon_iou(poly_a: np.ndarray, poly_b: np.ndarray, grid_size: int = 128) -> float:
    """Approximate IoU of two convex quads (normalized in [0, 1]) via rasterization."""
    from PIL import ImageDraw

    def raster(poly: np.ndarray) -> np.ndarray:
        im = Image.new("L", (grid_size, grid_size), 0)
        pts = [(float(x * grid_size), float(y * grid_size)) for x, y in poly]
        ImageDraw.Draw(im).polygon(pts, fill=1)
        return np.asarray(im, dtype=np.bool_)

    ma = raster(poly_a)
    mb = raster(poly_b)
    inter = int(np.logical_and(ma, mb).sum())
    union = int(np.logical_or(ma, mb).sum())
    return float(inter / union) if union > 0 else 0.0
