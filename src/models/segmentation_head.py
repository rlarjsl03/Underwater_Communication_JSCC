"""Gateway segmentation decoder operating on one received feature tensor."""

import torch
from torch import nn


class PlainSegmentationHead(nn.Sequential):
    def __init__(self, classes=2):
        super().__init__(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1),
            nn.GroupNorm(4, 8),
            nn.SiLU(),
            nn.Conv2d(8, classes, 3, padding=1),
        )


class SegmentationHead(nn.Module):
    """Decode the U-Net skips from received features at their fusion resolutions."""

    def __init__(self, classes=2):
        super().__init__()
        self.to_quarter = nn.ConvTranspose2d(32, 24, 4, stride=2, padding=1)
        self.unpack_quarter = nn.Sequential(nn.Conv2d(16, 48, 1), nn.PixelShuffle(2))
        self.fuse_quarter = nn.Sequential(nn.Conv2d(36, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU())
        self.to_half = nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1)
        self.unpack_half = nn.Sequential(nn.Conv2d(16, 128, 1), nn.PixelShuffle(4))
        self.fuse_half = nn.Sequential(nn.Conv2d(24, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.SiLU())
        self.output = nn.Sequential(
            nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1), nn.GroupNorm(4, 8), nn.SiLU(),
            nn.Conv2d(8, classes, 3, padding=1),
        )

    def forward(self, features):
        bottleneck, quarter_skip, half_skip = features.split((32, 16, 16), dim=1)
        quarter = self.fuse_quarter(torch.cat((self.to_quarter(bottleneck), self.unpack_quarter(quarter_skip)), dim=1))
        half = self.fuse_half(torch.cat((self.to_half(quarter), self.unpack_half(half_skip)), dim=1))
        return self.output(half)
