"""Time-varying, differentiable complex baseband surrogate."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from src.channel import AcousticChannel


def sample_seed(seed, sample_id, stream):
    payload = f"{seed}:{stream}:{sample_id}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") % (2**63 - 1)


class CIRBank(nn.Module):
    def __init__(self, taps, delays, fs_time, symbol_rate):
        super().__init__()
        taps = torch.as_tensor(taps)
        raw_delays = tuple(float(value) for value in delays)
        self.delays = tuple(int(value) for value in raw_delays)
        if (taps.ndim != 2 or not torch.is_complex(taps) or min(taps.shape) < 1
                or not torch.isfinite(taps).all() or len(self.delays) != taps.shape[1]
                or not self.delays or min(self.delays) < 0 or self.delays != raw_delays
                or not all(math.isfinite(rate) and rate > 0 for rate in (fs_time, symbol_rate))):
            raise ValueError("Need finite complex [time,tap] coefficients, integer delays and positive sample rates")
        self.register_buffer("taps", taps)
        self.fs_time = float(fs_time)
        self.symbol_rate = float(symbol_rate)

    @classmethod
    def load(cls, path, sha256):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"CIR bank SHA-256 changed: {path}")
        with np.load(path, allow_pickle=False) as bank:
            return cls(bank["taps"], bank["delays"], bank["fs_time"].item(), bank["symbol_rate"].item())

    def packet_start_indices(self, k, path_seeds):
        """Draw the same in-window snapshot starts used by the channel forward pass."""
        if max(self.delays) >= k:
            raise ValueError("maximum surrogate delay exceeds packet bounds")
        span = (k - 1) * self.fs_time / self.symbol_rate
        max_start = self.taps.shape[0] - 1 - math.ceil(span)
        if max_start < 0:
            raise ValueError("packet exceeds the available surrogate time window")
        return [random.Random(seed).randint(0, max_start) for seed in path_seeds]

    def forward(self, z, path_seeds):
        if not torch.is_complex(z) or z.ndim != 2 or min(z.shape) <= 0 or len(path_seeds) != z.shape[0]:
            raise ValueError("expected nonempty complex [B,k] and one path seed per row")
        k = z.shape[1]
        starts = z.real.new_tensor(self.packet_start_indices(k, path_seeds))
        positions = starts[:, None] + torch.arange(k, device=z.device, dtype=z.real.dtype) * (
            self.fs_time / self.symbol_rate)
        lower = positions.long()
        upper = (lower + 1).clamp_max(self.taps.shape[0] - 1)
        fraction = positions - lower
        t0, t1 = self.taps[lower], self.taps[upper]
        paths = (t0 + (t1 - t0) * fraction[..., None]).to(z.dtype)
        received = torch.zeros_like(z)
        for index, delay in enumerate(self.delays):
            if delay:
                delayed = torch.cat((torch.zeros_like(z[:, :delay]), z[:, :-delay]), dim=1)
            else:
                delayed = z
            received = received + paths[..., index] * delayed
        return received


class PairedChannel(nn.Module):
    """Use independent per-image seeds for paths and standardized complex noise."""

    def __init__(self, profile):
        super().__init__()
        self.profile = profile
        self.kind = profile["kind"]
        self.base = AcousticChannel(**profile.get("acoustic_options", {}))
        self.bank = (CIRBank.load(profile["bank_path"], profile["bank_sha256"])
                     if self.kind == "measured_surrogate" else None)
        if self.bank and not math.isclose(self.bank.symbol_rate, float(profile["symbol_rate_sps"])):
            raise ValueError("CIR bank symbol rate differs from its profile")
        if self.kind not in {"awgn", "synthetic", "measured_surrogate"}:
            raise ValueError(f"unsupported channel profile kind {self.kind}")

    def forward(self, z, *, snr_db, identifiers, seed):
        if not torch.is_complex(z) or z.ndim != 2 or min(z.shape) <= 0 or len(identifiers) != z.shape[0]:
            raise ValueError("expected nonempty complex [B,k] and one sample ID per row")
        paths = [sample_seed(seed, name, "propagation") for name in identifiers]
        if self.bank is not None:
            received = self.bank(z, paths)
        elif self.kind == "synthetic":
            received = torch.cat([self.base.propagate(frame, mode=self.profile["mode"],
                                                      speed_mps=self.profile.get("speed_mps", 0.),
                                                      realization_seed=path_seed)
                                  for frame, path_seed in zip(z.split(1), paths)])
        else:
            received = z
        return torch.cat([self.base.add_awgn(frame, snr_db, realization_seed=sample_seed(seed, name, "noise"))
                          for frame, name in zip(received.split(1), identifiers)])
