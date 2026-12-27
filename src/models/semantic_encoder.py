"""Small RGB encoder shared by the clean and semantic transmission models."""

import torch
from torch import nn


class PlainSemanticEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )


class SemanticEncoder(nn.Module):
    """Pack U-Net bottleneck and skip maps into one fixed-size transmit feature."""

    def __init__(self):
        super().__init__()
        self.half_scale = nn.Sequential(nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU())
        self.quarter_scale = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU())
        self.bottleneck = nn.Sequential(
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
        )
        self.pack_quarter = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(128, 16, 1), nn.GroupNorm(4, 16))
        self.pack_half = nn.Sequential(nn.PixelUnshuffle(4), nn.Conv2d(256, 16, 1), nn.GroupNorm(4, 16))

    def forward(self, image):
        half = self.half_scale(image)
        quarter = self.quarter_scale(half)
        return torch.cat((self.bottleneck(quarter), self.pack_quarter(quarter), self.pack_half(half)), dim=1)
