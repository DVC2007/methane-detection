"""Compact U-Net segmentation architecture and losses for methane plume detection."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two 3x3 Conv-BatchNorm-ReLU blocks with optional spatial dropout."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CompactUNet(nn.Module):
    """4-level compact U-Net for pixel-level binary methane plume segmentation.

    Input:  image [B, C, H, W] (float32), optional wind [B, 2] (reserved, unused in baseline)
    Output: logits [B, 1, H, W]
    """

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 24,
        out_channels: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = DoubleConv(in_channels, c, dropout=0.0)
        self.enc2 = DoubleConv(c, c * 2, dropout=0.0)
        self.enc3 = DoubleConv(c * 2, c * 4, dropout=dropout)
        self.bottleneck = DoubleConv(c * 4, c * 8, dropout=dropout)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c * 8, c * 4, dropout=dropout)

        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c * 4, c * 2, dropout=0.0)

        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c * 2, c, dropout=0.0)

        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    @staticmethod
    def _match_and_concat(upsampled: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if upsampled.shape[-2:] != skip.shape[-2:]:
            upsampled = F.interpolate(
                upsampled, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        return torch.cat([skip, upsampled], dim=1)

    def forward(
        self, x: torch.Tensor, wind: torch.Tensor | None = None
    ) -> torch.Tensor:
        _ = wind  # Kept in signature for contract compatibility with wind-aware variants
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(self._match_and_concat(self.up3(b), e3))
        d2 = self.dec2(self._match_and_concat(self.up2(d3), e2))
        d1 = self.dec1(self._match_and_concat(self.up1(d2), e1))
        return self.head(d1)


class BCEDiceLoss(nn.Module):
    """Combined BCE-with-logits + Soft Dice loss for imbalanced segmentation."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: float = 1.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.pos_weight = pos_weight
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pw = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
        bce_pixel = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pw, reduction="none"
        )
        bce_per_sample = bce_pixel.mean(dim=(1, 2, 3))

        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice_per_sample = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)

        loss = self.bce_weight * bce_per_sample + self.dice_weight * dice_per_sample
        if sample_weights is not None:
            w = sample_weights.to(device=logits.device, dtype=logits.dtype)
            return (loss * w).sum() / w.sum().clamp_min(1e-6)
        return loss.mean()


class FocalDiceLoss(nn.Module):
    """Focal BCE + Soft Dice loss designed for weak-plume pixel imbalance."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.75,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_pixel = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        focal_per_sample = focal_pixel.mean(dim=(1, 2, 3))

        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice_per_sample = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)

        loss = self.focal_weight * focal_per_sample + self.dice_weight * dice_per_sample
        if sample_weights is not None:
            w = sample_weights.to(device=logits.device, dtype=logits.dtype)
            return (loss * w).sum() / w.sum().clamp_min(1e-6)
        return loss.mean()
