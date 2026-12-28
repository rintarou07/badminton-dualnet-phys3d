"""FootNet: MobileNetV2 + CoordConv (5ch) + FPN Skip Decoder + Sigmoid (4 channels: Foot + Hip).

Implements Section 4.2 of ARCHITECTURE_SPEC.md:
  - Input: Landscape Court-ROI (B, 3, H=288, W=384) -> concatenated with 2 CoordConv channels
    inside forward() (can disable use_coordconv=False for Baseline Mốc 1 ablation).
  - Output: (B, 4, H=72, W=96) in (0, 1):
      Channel 0: Near_Foot
      Channel 1: Near_Hip
      Channel 2: Far_Foot
      Channel 3: Far_Hip
  - Exposes `encoder_parameters()` and `decoder_parameters()` for Stage-2 differential learning
    rates (lr_enc << lr_dec) so 55-stadium domain generalization is preserved during clean fine-tune.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from src.models.court_net import ConvBNReLU, append_coordconv_channels


class FootNet(nn.Module):
    """4-Channel Near/Far Foot & Hip Heatmap Detector on Landscape Court-ROI."""

    def __init__(
        self,
        num_channels: int = 4,
        pretrained_backbone: bool = True,
        use_coordconv: bool = True,
        fpn_dim: int = 128,
        num_keypoints: int | None = None,
        pretrained: bool | None = None,
    ) -> None:
        super().__init__()
        if num_keypoints is not None:
            num_channels = int(num_keypoints)
        if pretrained is not None:
            pretrained_backbone = bool(pretrained)
        self.num_channels = int(num_channels)
        self.use_coordconv = bool(use_coordconv)

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        base = mobilenet_v2(weights=weights)
        features = list(base.features.children())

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
                    new_conv.weight[:, 3:].zero_()
                else:
                    nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
                if old_conv.bias is not None and new_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
            first_seq[0] = new_conv

        # Dynamically probe stride boundaries (1/4, 1/8, 1/16)
        probe_h, probe_w = 288, 384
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

        self.lat_s16 = ConvBNReLU(ch_s16, fpn_dim, kernel_size=1)
        self.lat_s8 = ConvBNReLU(ch_s8, fpn_dim, kernel_size=1)
        self.smooth_s8 = ConvBNReLU(fpn_dim, fpn_dim, kernel_size=3)

        self.lat_s4 = ConvBNReLU(ch_s4, fpn_dim, kernel_size=1)
        self.head = nn.Sequential(
            ConvBNReLU(fpn_dim, fpn_dim, kernel_size=3),
            ConvBNReLU(fpn_dim, fpn_dim // 2, kernel_size=3),
            nn.Conv2d(fpn_dim // 2, self.num_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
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
        """Forward pass: (B, 3, 288, 384) -> (B, 4, 72, 96) in (0, 1)."""
        if self.use_coordconv:
            x = append_coordconv_channels(x)

        f4 = self.stage_s4(x)
        f8 = self.stage_s8(f4)
        f16 = self.stage_s16(f8)

        p16 = self.lat_s16(f16)
        p8 = self.smooth_s8(
            self.lat_s8(f8) + F.interpolate(p16, size=f8.shape[-2:], mode="bilinear", align_corners=False)
        )
        p4 = self.lat_s4(f4) + F.interpolate(p8, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(p4)
