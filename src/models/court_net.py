"""CourtNet: MobileNetV3-Large + CoordConv (5ch) + UNet/FPN Skip Decoder + Sigmoid (11 channels).

Implements Section 4.1.1 of ARCHITECTURE_SPEC.md:
  - Input: (B, 3, H=288, W=512) normalized RGB tensor -> dynamically concatenated with
    2 normalized coordinate channels (x_grid, y_grid) in [-1, 1] inside forward().
  - Supports both `--from-scratch` (pretrained_backbone=False) and ImageNet classification
    feature initialization (with zero-initialized weights on the 2 CoordConv channels).
  - Multi-scale FPN/UNet skip connections at stride 1/16, 1/8, and 1/4 preserve sharp 1-2px
    white court lines.
  - Mandatory Sigmoid() output in (0, 1) at (W=128, H=72).
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


def append_coordconv_channels(x: torch.Tensor) -> torch.Tensor:
    """Append 2 normalized (x_grid, y_grid) in [-1, 1] channels to (B, 3, H, W) tensor."""
    b, _, h, w = x.shape
    xs = torch.linspace(-1.0, 1.0, steps=w, device=x.device, dtype=x.dtype)
    ys = torch.linspace(-1.0, 1.0, steps=h, device=x.device, dtype=x.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
    return torch.cat([x, coords], dim=1)


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CourtNet(nn.Module):
    """11-Keypoint Court & Net-Top Heatmap Detector."""

    def __init__(
        self,
        num_keypoints: int = 11,
        pretrained_backbone: bool = True,
        use_coordconv: bool = True,
        fpn_dim: int = 128,
        pretrained: bool | None = None,
    ) -> None:
        super().__init__()
        if pretrained is not None:
            pretrained_backbone = bool(pretrained)
        self.num_keypoints = int(num_keypoints)
        self.use_coordconv = bool(use_coordconv)

        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        base = mobilenet_v3_large(weights=weights)
        features = list(base.features.children())

        # Expand first Conv2d from 3 channels to 5 channels when CoordConv is enabled
        in_ch = 5 if self.use_coordconv else 3
        first_seq = features[0]
        old_conv: nn.Conv2d = first_seq[0]
        if in_ch != old_conv.in_channels:
            new_conv = nn.Conv2d(
                in_ch,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=(old_conv.bias is not None),
            )
            with torch.no_grad():
                if pretrained_backbone:
                    new_conv.weight[:, :3].copy_(old_conv.weight)
                    # Section 4.1.1 Line 80: zero-init CoordConv channels to preserve feature stats
                    new_conv.weight[:, 3:].zero_()
                else:
                    nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
                if old_conv.bias is not None and new_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
            first_seq[0] = new_conv

        # Dynamically probe stride boundaries (1/4, 1/8, 1/16) and truncate unused 1/32 stage
        probe_h, probe_w = 288, 512
        x_probe = torch.zeros(1, in_ch, probe_h, probe_w)
        idx_s4 = idx_s8 = idx_s16 = -1
        ch_s4 = ch_s8 = ch_s16 = 0

        with torch.no_grad():
            for idx, layer in enumerate(features):
                x_probe = layer(x_probe)
                sh = probe_h // x_probe.shape[-2]
                if sh == 4:
                    idx_s4, ch_s4 = idx, int(x_probe.shape[1])
                elif sh == 8:
                    idx_s8, ch_s8 = idx, int(x_probe.shape[1])
                elif sh == 16:
                    idx_s16, ch_s16 = idx, int(x_probe.shape[1])

        assert idx_s4 >= 0 and idx_s8 > idx_s4 and idx_s16 > idx_s8
        self.stage_s4 = nn.Sequential(*features[: idx_s4 + 1])
        self.stage_s8 = nn.Sequential(*features[idx_s4 + 1 : idx_s8 + 1])
        self.stage_s16 = nn.Sequential(*features[idx_s8 + 1 : idx_s16 + 1])

        # Lightweight FPN / UNet Skip-Connection Decoder (1/16 -> 1/8 -> 1/4)
        self.lat_s16 = ConvBNReLU(ch_s16, fpn_dim, kernel_size=1)
        self.lat_s8 = ConvBNReLU(ch_s8, fpn_dim, kernel_size=1)
        self.smooth_s8 = ConvBNReLU(fpn_dim, fpn_dim, kernel_size=3)

        self.lat_s4 = ConvBNReLU(ch_s4, fpn_dim, kernel_size=1)
        self.head = nn.Sequential(
            ConvBNReLU(fpn_dim, fpn_dim, kernel_size=3),
            ConvBNReLU(fpn_dim, fpn_dim // 2, kernel_size=3),
            nn.Conv2d(fpn_dim // 2, self.num_keypoints, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        # Initialize final bias to -2.19 (sigmoid ~ 0.10) for stable sparse peak training
        nn.init.constant_(self.head[-2].bias, -2.19)

    def encoder_parameters(self) -> List[nn.Parameter]:
        return (
            list(self.stage_s4.parameters())
            + list(self.stage_s8.parameters())
            + list(self.stage_s16.parameters())
        )

    def decoder_parameters(self) -> List[nn.Parameter]:
        return (
            list(self.lat_s16.parameters())
            + list(self.lat_s8.parameters())
            + list(self.smooth_s8.parameters())
            + list(self.lat_s4.parameters())
            + list(self.head.parameters())
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: (B, 3, 288, 512) -> (B, 11, 72, 128) in (0, 1)."""
        if self.use_coordconv:
            x = append_coordconv_channels(x)

        f4 = self.stage_s4(x)    # stride 1/4: (B, ch_s4, 72, 128)
        f8 = self.stage_s8(f4)   # stride 1/8: (B, ch_s8, 36, 64)
        f16 = self.stage_s16(f8)  # stride 1/16: (B, ch_s16, 18, 32)

        p16 = self.lat_s16(f16)
        p8 = self.smooth_s8(
            self.lat_s8(f8) + F.interpolate(p16, size=f8.shape[-2:], mode="bilinear", align_corners=False)
        )
        p4 = self.lat_s4(f4) + F.interpolate(p8, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(p4)
