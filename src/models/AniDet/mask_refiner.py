"""High-resolution mask refiner (U-Net style skip connections).

Why: the original mask decoder sees only the stride-16 fused feature (32 x 32 for a 512 input).
Error analysis (script/analyze_errors.py) showed that images whose tampered area is < 10 % lose
about 55 % of the missing pixel F1: small regions turn into blobs (over-segmentation) and thin
ones (hair, outlines) vanish. This module brings back high-resolution information:
    - fused backbone features at 1/4 (96 ch) and 1/8 (192 ch) resolution,
    - a light conv branch on the high-frequency input (RGB + DCT/shearlet, 6 ch) at 1/2,
and predicts a RESIDUAL at 1/2 resolution that AniDet adds to the (full-size) coarse logits.
The last conv starts at zero, so a fresh refiner leaves a loaded checkpoint's predictions
exactly unchanged and fine-tuning starts from the old model instead of from noise.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ================== Constants ==================
QUARTER_CHANNELS = 96   # fused stage-1 feature (1/4 resolution)
EIGHTH_CHANNELS = 192   # fused stage-2 feature (1/8 resolution)
INPUT_CHANNELS = 6      # RGB + high-frequency map
SKIP_CHANNELS = 64      # width of the 1/4 decoder stage
HALF_CHANNELS = 32      # width of the 1/2 decoder stage


def conv_bn_relu(in_channels, out_channels, kernel_size=3, stride=1):
    """Conv -> BatchNorm -> ReLU, 'same' padding."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class MaskRefiner(nn.Module):
    """Predict a 1/2-resolution logit residual for the coarse 1/4-resolution mask."""

    def __init__(self):
        super().__init__()
        # 1/4: project both skips, then mix them with the coarse logits
        self.quarter_skip = conv_bn_relu(QUARTER_CHANNELS, SKIP_CHANNELS, kernel_size=1)
        self.eighth_skip = conv_bn_relu(EIGHTH_CHANNELS, SKIP_CHANNELS, kernel_size=1)
        self.quarter_fuse = nn.Sequential(
            conv_bn_relu(SKIP_CHANNELS * 2 + 1, SKIP_CHANNELS),
            conv_bn_relu(SKIP_CHANNELS, SKIP_CHANNELS),
        )
        # 1/2: shallow features straight from the high-frequency input
        self.input_branch = nn.Sequential(
            conv_bn_relu(INPUT_CHANNELS, HALF_CHANNELS, stride=2),
            conv_bn_relu(HALF_CHANNELS, HALF_CHANNELS),
        )
        self.half_fuse = conv_bn_relu(SKIP_CHANNELS + HALF_CHANNELS, HALF_CHANNELS)
        self.residual_head = nn.Conv2d(HALF_CHANNELS, 1, kernel_size=3, padding=1)
        # Zero start: refined logits == upsampled coarse logits until training changes it
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, coarse_logits, quarter_feat, eighth_feat, input_high):
        """
        Args:
            coarse_logits (Tensor): B x 1 x H/4 x W/4 logits of the original decoder.
            quarter_feat (Tensor): B x 96 x H/4 x W/4 fused feature.
            eighth_feat (Tensor): B x 192 x H/8 x W/8 fused feature.
            input_high (Tensor): B x 6 x H x W network input (RGB + high frequency).

        Returns:
            Tensor: B x 1 x H/2 x W/2 logit residual (all zeros before training).
        """
        quarter_size = quarter_feat.shape[-2:]
        eighth_up = F.interpolate(self.eighth_skip(eighth_feat), size=quarter_size,
                                  mode="bilinear", align_corners=False)
        coarse_quarter = F.interpolate(coarse_logits, size=quarter_size, mode="bilinear", align_corners=False)
        x = torch.cat([self.quarter_skip(quarter_feat), eighth_up, coarse_quarter], dim=1)
        x = self.quarter_fuse(x)

        input_feat = self.input_branch(input_high)
        half_size = input_feat.shape[-2:]
        x = F.interpolate(x, size=half_size, mode="bilinear", align_corners=False)
        x = self.half_fuse(torch.cat([x, input_feat], dim=1))
        return self.residual_head(x)
