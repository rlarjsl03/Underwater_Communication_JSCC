"""Simplified image-reconstruction DeepJSCC baseline.

This is not an exact reproduction of the architecture or training recipe from
Bourtsoulatze, Kurka, and Gündüz (2019).
"""

import torch
from torch import nn


class ConvDeepJSCC(nn.Module):
    def __init__(self, channel_uses: int = 1024, img_size: int = 128):
        super().__init__()
        if img_size != 128 or channel_uses not in (512, 1024, 2048, 4096):
            raise ValueError('supports img_size=128 and k=512/1024/2048/4096')
        ch = channel_uses // 128    # output tensor [B, ch, 16,16] -> k complex numbers
        self.channel_uses = channel_uses
        self.latent_channels = ch
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.PReLU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.PReLU(),
            nn.Conv2d(64, 96, 5, stride=2, padding=2), nn.PReLU(),
            nn.Conv2d(96, ch, 3, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(ch, 96, 4, stride=2, padding=1), nn.PReLU(),
            nn.ConvTranspose2d(96, 64, 4, stride=2, padding=1), nn.PReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.PReLU(),
            nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor):
        if x.ndim != 4 or x.shape[1:] != (3, 128, 128):
            raise ValueError(f'expected image tensor [B,3,128,128], got {tuple(x.shape)}')
        h = self.encoder(x)
        batch_size = h.shape[0]
        pair = h.reshape(batch_size, self.channel_uses, 2).contiguous()
        z = torch.view_as_complex(pair)
        # Enforce one unit of average complex-symbol power per encoded frame.
        power = z.abs().square().mean(dim=1, keepdim=True).clamp_min(1e-10)
        return z / torch.sqrt(power)

    def decode(self, y: torch.Tensor):
        if not torch.is_complex(y) or y.ndim != 2 or y.shape[1] != self.channel_uses:
            raise ValueError(f'expected complex tensor [B,{self.channel_uses}]')
        pair = torch.view_as_real(y.contiguous())
        h = pair.reshape(y.shape[0], self.latent_channels, 16, 16)
        return self.decoder(h)

    def forward(
        self,
        x,
        channel,
        channel_config=None,
        *,
        snr_db=None,
        mode=None,
        speed_mps=None,
        realization_seed=None,
    ):
        z = self.encode(x)
        y = channel(
            z,
            channel_config,
            snr_db=snr_db,
            mode=mode,
            speed_mps=speed_mps,
            realization_seed=realization_seed,
        )
        return self.decode(y)
