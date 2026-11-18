import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ShearletFrequencyExtractor(nn.Module):
    """
    Pure-PyTorch Shearlet-style multi-directional high-frequency extractor (GPU accelerated).
    Mimics the anisotropic nature of Shearlets: extracts multi-directional edge responses and squeezes them back to 3 channels via energy aggregation.
    """

    def __init__(self, in_channels=3, num_directions=8):
        super(ShearletFrequencyExtractor, self).__init__()
        if num_directions != 8:
            raise ValueError("Only num_directions=8 (8 directions) is supported")

        self.in_channels = in_channels
        self.num_directions = num_directions

        # 1. Build 8 directional high-pass edge filters (3x3 compact support, compass/Prewitt style)
        # Direction order: N, NE, E, SE, S, SW, W, NW
        kernel_n = torch.tensor([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=torch.float32)
        kernel_ne = torch.tensor([[0, -1, -1], [1, 0, -1], [1, 1, 0]], dtype=torch.float32)
        kernel_e = torch.tensor([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=torch.float32)
        kernel_se = torch.tensor([[1, 1, 0], [1, 0, -1], [0, -1, -1]], dtype=torch.float32)
        kernel_s = torch.tensor([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=torch.float32)
        kernel_sw = torch.tensor([[0, 1, 1], [-1, 0, 1], [-1, -1, 0]], dtype=torch.float32)
        kernel_w = torch.tensor([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=torch.float32)
        kernel_nw = torch.tensor([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]], dtype=torch.float32)

        # 2. Stack into conv kernels of shape [8, 1, 3, 3]
        kernels = torch.stack(
            [kernel_n, kernel_ne, kernel_e, kernel_se, kernel_s, kernel_sw, kernel_w, kernel_nw]
        ).unsqueeze(1)

        # 3. Replicate for every input channel (grouped / depthwise conv, so channels do not mix)
        # Shape becomes [in_channels * 8, 1, 3, 3]
        self.weight = nn.Parameter(kernels.repeat(in_channels, 1, 1, 1), requires_grad=False)

    def forward(self, x):
        """
        x: input image tensor of shape [Batch, 3, H, W]
        """
        B, C, H, W = x.shape

        # 1. Fast GPU filtering: extract the 4 directional features of all 3 channels at once
        # Output shape: [Batch, in_channels * num_directions, H, W]
        out = F.conv2d(x, self.weight.to(x.device), padding=1, groups=C)

        # 2. Reshape to [Batch, in_channels, num_directions, H, W]
        out = out.view(B, C, self.num_directions, H, W)

        # 3. Energy aggregation: total high-frequency energy over all directions (L2 norm)
        # This squeezes the rich Shearlet response back into 3 channels, a drop-in fit for the original model!
        # Output high_freq_magnitude shape: [Batch, 3, H, W]
        high_freq_magnitude = torch.sqrt(torch.sum(out ** 2, dim=2) + 1e-8)

        # 4. Energy normalization: magnitude grows roughly as sqrt(K) with K directions, so divide by sqrt(K) to keep the scale
        high_freq_magnitude = high_freq_magnitude / math.sqrt(float(self.num_directions))

        return high_freq_magnitude