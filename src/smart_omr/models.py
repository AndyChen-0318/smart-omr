"""PyTorch deep learning architectures for SmartOMR (Stage 1 CornerNet & Stage 2 BubbleNet)."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def append_coord_channels(x: torch.Tensor) -> torch.Tensor:
    """Append normalized (x, y) coordinate channels in [-1, 1] (CoordConv)."""
    b, _, h, w = x.shape
    device = x.device
    dtype = x.dtype
    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1).expand(b, 1, h, w)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    return torch.cat([x, xx, yy], dim=1)


class ConvBNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResSEBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, use_se: bool = True):
        super().__init__()
        self.conv1 = ConvBNAct(c_in, c_out, k=3, s=stride, p=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.se = SEBlock(c_out) if use_se else nn.Identity()
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
            if stride != 1 or c_in != c_out
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.se(self.conv2(self.conv1(x)))
        return self.act(out + self.shortcut(x))


# =====================================================================
# Stage 1: Sheet 4-Corner Localization Models (Baseline vs CoordConv-DSNT)
# =====================================================================

class CornerNetFC(nn.Module):
    """Baseline Stage-1 corner regressor: standard CNN + GlobalAvgPool + FC."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBNAct(3, 24, k=3, s=2, p=1),     # 128
            ResSEBlock(24, 40, stride=2, use_se=False),   # 64
            ResSEBlock(40, 64, stride=2, use_se=False),   # 32
            ResSEBlock(64, 96, stride=2, use_se=False),   # 16
            ResSEBlock(96, 128, stride=2, use_se=False),  # 8
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 8),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        feat = self.backbone(x)
        coords = self.head(feat).view(-1, 4, 2)
        return coords, None


class CornerNetDSNT(nn.Module):
    """Ours Stage-1 corner localizer: CoordConv Encoder-Decoder + Differentiable Spatial Soft-Argmax (DSNT).

    Input:  (B, 3, 256, 256) RGB in [0, 1]
    Output: coords (B, 4, 2) normalized in [0, 1] for (TL, TR, BR, BL),
            heatmaps (B, 4, 64, 64) probability distributions.
    """

    def __init__(self):
        super().__init__()
        # Encoder (with CoordConv at input)
        self.stem = ConvBNAct(5, 24, k=3, s=2, p=1)            # 128
        self.enc1 = ResSEBlock(24, 40, stride=2, use_se=True)  # 64 (skip)
        self.enc2 = ResSEBlock(40, 64, stride=2, use_se=True)  # 32 (skip)
        self.enc3 = ResSEBlock(64, 96, stride=2, use_se=True)  # 16
        self.bottleneck = nn.Sequential(
            ResSEBlock(98, 128, stride=2, use_se=True),        # 8 (with CoordConv!)
            ResSEBlock(128, 128, stride=1, use_se=True),
        )

        # Lightweight FPN-style Decoder back to 64x64 heatmap
        self.dec3 = ConvBNAct(128 + 96, 80, k=3, s=1, p=1)
        self.dec2 = ConvBNAct(80 + 64, 56, k=3, s=1, p=1)
        self.dec1 = nn.Sequential(
            ConvBNAct(56 + 40, 40, k=3, s=1, p=1),
            ResSEBlock(40, 40, stride=1, use_se=True),
        )
        self.heatmap_head = nn.Conv2d(40, 4, kernel_size=1)

        # Precompute 64x64 coordinate grid in [0, 1]
        grid = (torch.arange(64, dtype=torch.float32) + 0.5) / 64.0
        self.register_buffer("grid_x", grid.view(1, 1, 1, 64))
        self.register_buffer("grid_y", grid.view(1, 1, 64, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c0 = self.stem(append_coord_channels(x))
        e1 = self.enc1(c0)   # (B, 40, 64, 64)
        e2 = self.enc2(e1)   # (B, 64, 32, 32)
        e3 = self.enc3(e2)   # (B, 96, 16, 16)
        b = self.bottleneck(append_coord_channels(e3))  # (B, 128, 8, 8)

        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        logits = self.heatmap_head(d1)  # (B, 4, 64, 64)
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)

        exp_x = (probs * self.grid_x).sum(dim=(2, 3))  # (B, 4)
        exp_y = (probs * self.grid_y).sum(dim=(2, 3))  # (B, 4)
        coords = torch.stack([exp_x, exp_y], dim=-1)   # (B, 4, 2)
        return coords, probs


def dsnt_loss(
    pred_coords: torch.Tensor,
    pred_heatmaps: torch.Tensor,
    gt_coords: torch.Tensor,
    sigma: float = 0.04,
) -> torch.Tensor:
    """Combined Smooth-L1 coordinate loss + Gaussian KL heatmap regularization (DSNT)."""
    coord_loss = F.smooth_l1_loss(pred_coords, gt_coords, beta=0.02)

    # Target isotropic Gaussian heatmap centered at gt_coords
    grid = (torch.arange(64, device=pred_coords.device, dtype=pred_coords.dtype) + 0.5) / 64.0
    gx = grid.view(1, 1, 1, 64)
    gy = grid.view(1, 1, 64, 1)
    tx = gt_coords[:, :, 0].view(-1, 4, 1, 1)
    ty = gt_coords[:, :, 1].view(-1, 4, 1, 1)
    dist2 = (gx - tx) ** 2 + (gy - ty) ** 2
    target_hm = torch.exp(-0.5 * dist2 / (sigma ** 2))
    target_hm = target_hm / target_hm.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)

    kl = F.kl_div(pred_heatmaps.clamp_min(1e-8).log(), target_hm, reduction="batchmean")
    return coord_loss + 0.015 * kl


# =====================================================================
# Stage 2: 4-Class Bubble State Classification (Blank/Filled/Erased/Crossed)
# =====================================================================

def make_dual_channel_patch(patches: torch.Tensor) -> torch.Tensor:
    """Convert (B, 1, H, W) grayscale patches into 2-channel illumination-invariant tensor.

    Channel 0: Raw normalized grayscale intensity.
    Channel 1: Local border-subtracted darkness map = clip(border_median - pixel, -0.5, 1.0),
               canceling directional lighting & cast shadow brightness shifts!
    """
    # Extract outer 4px paper border around the 32x48 patch
    top = patches[:, :, :4, :].flatten(2)
    bot = patches[:, :, -4:, :].flatten(2)
    left = patches[:, :, 4:-4, :5].flatten(2)
    right = patches[:, :, 4:-4, -5:].flatten(2)
    border = torch.cat([top, bot, left, right], dim=2)
    bg_med = border.median(dim=2).values.unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1, 1)
    contrast = torch.clamp(bg_med - patches, -0.5, 1.0)
    return torch.cat([patches, contrast], dim=1)


class BubbleCNNPlain(nn.Module):
    """Baseline Stage-2 lightweight 3-layer CNN (raw 1-channel input, no SE, no residual)."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            ConvBNAct(1, 16, k=3, s=1, p=1),
            nn.MaxPool2d(2),                     # 16x24
            ConvBNAct(16, 32, k=3, s=1, p=1),
            nn.MaxPool2d(2),                     # 8x12
            ConvBNAct(32, 64, k=3, s=1, p=1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class BubbleSENet(nn.Module):
    """Ours Stage-2 4-class bubble recognizer: Dual-Channel Local-Contrast + ResSE + Avg/Max Pool.

    Distinguishes Blank / Filled / Erased-Smudge / Crossed-Out under severe shadows & low pressure.
    """

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.stem = ConvBNAct(2, 24, k=3, s=1, p=1)              # 32x48
        self.stage1 = ResSEBlock(24, 32, stride=2, use_se=True)  # 16x24
        self.stage2 = ResSEBlock(32, 56, stride=2, use_se=True)  # 8x12
        self.stage3 = ResSEBlock(56, 88, stride=2, use_se=True)  # 4x6
        self.head = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(88 * 2, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = make_dual_channel_patch(x)
        f = self.stage3(self.stage2(self.stage1(self.stem(x2))))
        gap = F.adaptive_avg_pool2d(f, 1).flatten(1)
        gmp = F.adaptive_max_pool2d(f, 1).flatten(1)
        return self.head(torch.cat([gap, gmp], dim=1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
