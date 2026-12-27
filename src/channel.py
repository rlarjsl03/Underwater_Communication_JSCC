"""Differentiable complex-baseband channels for diagnostic JSCC experiments.

This module does not model a complete underwater acoustic modem. Integer-delay
baseband taps approximate multipath at one complex sample per symbol. Pulse
shaping, synchronization, equalization, frame-to-frame ISI, path loss, and
modem overhead are intentionally outside the current scope.

The residual-Doppler mode applies per-path narrowband phase drift. It does not
include wideband time scaling or resampling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

import torch
from torch import nn


MODE_ALIASES = {
    "awgn": "awgn",
    "fixed_multipath": "fixed_multipath",
    "random_phase_multipath": "random_phase_multipath",
    "residual_doppler": "residual_doppler",
    "uwa_fixed": "fixed_multipath",
    "uwa_static": "random_phase_multipath",
    "uwa_doppler": "residual_doppler",
}


@dataclass(frozen=True)
class ChannelRuntimeConfig:
    """Per-call channel settings suitable for the semantic-codec interface."""

    snr_db: float = 10.0
    mode: str = "awgn"
    speed_mps: float = 0.0
    realization_seed: int | None = None


def canonical_mode(mode: str) -> str:
    try:
        return MODE_ALIASES[mode]
    except KeyError as exc:
        choices = ", ".join(sorted(MODE_ALIASES))
        raise ValueError(f"unknown channel mode {mode!r}; choose one of: {choices}") from exc


class AcousticChannel(nn.Module):
    """Complex-baseband AWGN and finite-frame multipath channel.

    Delays are configured either in milliseconds or integer symbol intervals.
    Millisecond delays must map to integer samples at ``symbol_rate`` so that no
    hidden fractional-delay approximation is introduced.
    """

    def __init__(
        self,
        symbol_rate: float = 2000.0,
        delays: Sequence[int] | None = None,
        delays_ms: Sequence[float] | None = None,
        relative_amplitudes: Sequence[float] = (1.0, 0.55, 0.30),
        carrier_hz: float = 12000.0,
        sound_speed_mps: float = 1500.0,
    ) -> None:
        super().__init__()
        if symbol_rate <= 0 or carrier_hz <= 0 or sound_speed_mps <= 0:
            raise ValueError("symbol rate, carrier frequency, and sound speed must be positive")
        if delays is not None and delays_ms is not None:
            raise ValueError("provide delays or delays_ms, not both")

        if delays is None and delays_ms is None:
            delays_ms = (0.0, 4.0, 12.0)
        if delays_ms is not None:
            raw_taps = [float(delay_ms) * float(symbol_rate) / 1000.0 for delay_ms in delays_ms]
            rounded_taps = [round(value) for value in raw_taps]
            if any(not math.isclose(value, rounded, abs_tol=1e-7) for value, rounded in zip(raw_taps, rounded_taps)):
                raise ValueError(
                    "each delay_ms must map to an integer symbol delay at the configured symbol_rate"
                )
            delay_taps = tuple(int(value) for value in rounded_taps)
            delay_values_ms = tuple(float(value) for value in delays_ms)
        else:
            delay_taps = tuple(int(value) for value in delays or ())
            if any(float(value) != int(value) for value in delays or ()):
                raise ValueError("delays must contain integer symbol intervals")
            delay_values_ms = tuple(value * 1000.0 / float(symbol_rate) for value in delay_taps)

        amplitudes = tuple(float(value) for value in relative_amplitudes)
        if not delay_taps or len(delay_taps) != len(amplitudes):
            raise ValueError("delays and relative_amplitudes must be non-empty and have equal length")
        if min(delay_taps) < 0:
            raise ValueError("multipath delays must be nonnegative")
        if any(value < 0 for value in amplitudes) or not any(value > 0 for value in amplitudes):
            raise ValueError("path amplitudes must be nonnegative with at least one positive value")

        self.symbol_rate = float(symbol_rate)
        self.delays = delay_taps
        self.delays_ms = delay_values_ms
        self.amplitudes = amplitudes
        self.carrier_hz = float(carrier_hz)
        self.sound_speed_mps = float(sound_speed_mps)

    def describe(self) -> dict[str, object]:
        """Return JSON-serializable physical assumptions for experiment logs."""

        return {
            "model": "differentiable_complex_baseband",
            "symbol_rate_symbols_per_s": self.symbol_rate,
            "carrier_hz": self.carrier_hz,
            "sound_speed_mps": self.sound_speed_mps,
            "delay_symbols": list(self.delays),
            "delay_ms": list(self.delays_ms),
            "relative_path_amplitudes": list(self.amplitudes),
            "noise_reference": "post-multipath finite-frame signal power",
            "noise_generation": (
                "complex Gaussian draw normalized per frame to exact measured SNR; "
                "normalization weakly couples finite-frame noise samples"
            ),
            "limitations": [
                "not a complete underwater acoustic modem",
                "no pulse shaping, synchronization, equalization, or cross-frame ISI",
                "no path loss or link budget",
                "residual Doppler is narrowband phase drift without wideband time scaling",
            ],
        }

    @staticmethod
    def _generator(device: torch.device, seed: int | None) -> torch.Generator | None:
        if seed is None:
            return None
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        return generator

    @staticmethod
    def _rand(
        shape: tuple[int, ...],
        reference: torch.Tensor,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        return torch.rand(
            shape,
            device=reference.device,
            dtype=reference.real.dtype,
            generator=generator,
        )

    @staticmethod
    def _randn(
        shape: tuple[int, ...],
        reference: torch.Tensor,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        return torch.randn(
            shape,
            device=reference.device,
            dtype=reference.real.dtype,
            generator=generator,
        )

    def propagate(
        self,
        z: torch.Tensor,
        mode: str = "awgn",
        speed_mps: float = 0.0,
        realization_seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply noiseless propagation while preserving ``[batch, channel_uses]``."""

        if not torch.is_complex(z) or z.ndim != 2:
            raise ValueError("z must be a complex tensor with shape [batch, channel_uses]")
        mode = canonical_mode(mode)
        if mode == "awgn":
            return z

        batch, symbol_count = z.shape
        if generator is None:
            generator = self._generator(z.device, realization_seed)
        received = torch.zeros_like(z)
        time_s = torch.arange(
            symbol_count,
            device=z.device,
            dtype=z.real.dtype,
        ) / self.symbol_rate
        tap_norm = math.sqrt(sum(amplitude * amplitude for amplitude in self.amplitudes))
        maximum_doppler_hz = abs(float(speed_mps)) * self.carrier_hz / self.sound_speed_mps

        for tap_index, (delay, amplitude) in enumerate(zip(self.delays, self.amplitudes)):
            if delay >= symbol_count or amplitude == 0:
                continue
            if mode == "fixed_multipath":
                initial_phase = torch.full(
                    (batch, 1),
                    tap_index * 0.7,
                    device=z.device,
                    dtype=z.real.dtype,
                )
            else:
                initial_phase = 2.0 * math.pi * self._rand((batch, 1), z, generator)

            if mode == "residual_doppler":
                doppler_hz = (
                    2.0 * self._rand((batch, 1), z, generator) - 1.0
                ) * maximum_doppler_hz
            else:
                doppler_hz = torch.zeros(
                    (batch, 1),
                    device=z.device,
                    dtype=z.real.dtype,
                )

            phase = initial_phase + 2.0 * math.pi * doppler_hz * time_s.unsqueeze(0)
            magnitude = torch.full_like(phase, amplitude / tap_norm)
            path_gain = torch.polar(magnitude, phase)
            if delay == 0:
                delayed = z
            else:
                delayed = torch.cat((torch.zeros_like(z[:, :delay]), z[:, :-delay]), dim=1)
            received = received + path_gain * delayed

        return received

    def add_awgn(
        self,
        signal: torch.Tensor,
        snr_db: float,
        realization_seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Add finite-frame normalized complex AWGN at an exact measured SNR."""

        if not torch.is_complex(signal) or signal.ndim != 2:
            raise ValueError("signal must be a complex tensor with shape [batch, channel_uses]")
        if not math.isfinite(float(snr_db)):
            raise ValueError("snr_db must be finite")
        if generator is None:
            generator = self._generator(signal.device, realization_seed)

        signal_power = signal.abs().square().mean(dim=1, keepdim=True).clamp_min(1e-12)
        target_noise_power = signal_power / (10.0 ** (float(snr_db) / 10.0))
        real_noise = self._randn(tuple(signal.shape), signal, generator)
        imag_noise = self._randn(tuple(signal.shape), signal, generator)
        unit_noise = torch.complex(real_noise, imag_noise)
        unit_power = unit_noise.abs().square().mean(dim=1, keepdim=True).clamp_min(1e-12)
        noise = unit_noise * torch.sqrt(target_noise_power / unit_power)
        return signal + noise

    def forward(
        self,
        z: torch.Tensor,
        config: ChannelRuntimeConfig | Mapping[str, object] | None = None,
        *,
        snr_db: float | None = None,
        mode: str | None = None,
        speed_mps: float | None = None,
        realization_seed: int | None = None,
    ) -> torch.Tensor:
        """Apply propagation and noise using kwargs or ``ChannelRuntimeConfig``.

        Passing a runtime config supports the integration contract
        ``acoustic_channel(complex_symbols, config)``. Keyword arguments remain
        available for backward compatibility with the original starter.
        """

        if config is None:
            values: dict[str, object] = asdict(ChannelRuntimeConfig())
        elif isinstance(config, ChannelRuntimeConfig):
            values = asdict(config)
        elif isinstance(config, Mapping):
            values = asdict(ChannelRuntimeConfig())
            values.update(config)
        else:
            raise TypeError("config must be ChannelRuntimeConfig, a mapping, or None")

        if snr_db is not None:
            values["snr_db"] = snr_db
        if mode is not None:
            values["mode"] = mode
        if speed_mps is not None:
            values["speed_mps"] = speed_mps
        if realization_seed is not None:
            values["realization_seed"] = realization_seed

        resolved_mode = canonical_mode(str(values["mode"]))
        resolved_seed = values.get("realization_seed")
        seed = None if resolved_seed is None else int(resolved_seed)
        generator = self._generator(z.device, seed)
        propagated = self.propagate(
            z,
            mode=resolved_mode,
            speed_mps=float(values["speed_mps"]),
            generator=generator,
        )
        return self.add_awgn(
            propagated,
            snr_db=float(values["snr_db"]),
            generator=generator,
        )
