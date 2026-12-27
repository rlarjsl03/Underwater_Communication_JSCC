"""Learnable JSCC codec for a configurable semantic feature map.

The default integration contract is ``[B, 64, 16, 16]``. This module is a
baseline interface, not a validated optimal semantic transmission system.
"""

from __future__ import annotations

import torch
from torch import nn


class FeatureJSCCCodec(nn.Module):
    def __init__(
        self,
        feature_channels: int = 64,
        spatial_size: int = 16,
        channel_uses: int = 1024,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        if min(feature_channels, spatial_size, channel_uses, hidden) <= 0:
            raise ValueError("feature shape, channel uses, and hidden size must be positive")
        if (2 * channel_uses) % (spatial_size**2) != 0:
            raise ValueError("2 * channel_uses must be divisible by spatial_size squared")
        encoded_channels = (2 * channel_uses) // (spatial_size**2)
        self.feature_channels = feature_channels
        self.spatial_size = spatial_size
        self.channel_uses = channel_uses
        self.encoded_channels = encoded_channels
        self.analysis = nn.Sequential(
            nn.Conv2d(feature_channels, hidden, 3, padding=1),
            nn.PReLU(),
            nn.Conv2d(hidden, encoded_channels, 1),
        )
        self.synthesis = nn.Sequential(
            nn.Conv2d(encoded_channels, hidden, 3, padding=1),
            nn.PReLU(),
            nn.Conv2d(hidden, feature_channels, 1),
        )

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        expected_shape = (
            self.feature_channels,
            self.spatial_size,
            self.spatial_size,
        )
        if features.ndim != 4 or tuple(features.shape[1:]) != expected_shape:
            raise ValueError(
                f"expected [B,{self.feature_channels},{self.spatial_size},{self.spatial_size}], "
                f"got {tuple(features.shape)}"
            )
        pairs = self.analysis(features).reshape(
            features.shape[0],
            self.channel_uses,
            2,
        ).contiguous()
        symbols = torch.view_as_complex(pairs)
        frame_power = symbols.abs().square().mean(dim=1, keepdim=True).clamp_min(1e-10)
        return symbols / frame_power.sqrt()

    def decode(self, received_symbols: torch.Tensor) -> torch.Tensor:
        if (
            received_symbols.ndim != 2
            or received_symbols.shape[1] != self.channel_uses
            or not torch.is_complex(received_symbols)
        ):
            raise ValueError(f"expected complex tensor [B,{self.channel_uses}]")
        pairs = torch.view_as_real(received_symbols.contiguous())
        encoded = pairs.reshape(
            received_symbols.shape[0],
            self.encoded_channels,
            self.spatial_size,
            self.spatial_size,
        )
        return self.synthesis(encoded)

    def forward(
        self,
        features: torch.Tensor,
        channel,
        channel_config=None,
        *,
        snr_db=None,
        mode=None,
        speed_mps=None,
        realization_seed=None,
    ) -> torch.Tensor:
        complex_symbols = self.encode(features)
        received_symbols = channel(
            complex_symbols,
            channel_config,
            snr_db=snr_db,
            mode=mode,
            speed_mps=speed_mps,
            realization_seed=realization_seed,
        )
        return self.decode(received_symbols)
