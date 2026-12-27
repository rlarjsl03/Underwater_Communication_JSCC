"""Evaluation-only bridge to the official measured-channel ``replay`` API.

The exact official function accepts a real passband waveform.  The optional
JSCC-symbol helper below performs explicit interpolation/upconversion and
oracle peak-delay alignment.  It is deliberately non-differentiable and is not
used for training.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.signal import resample_poly, welch

from data_adapters.uwa_channels import (
    generate_noise,
    inspect_channel,
    inspect_noise,
    official_replay,
    open_channel,
)


@dataclass(frozen=True)
class ReplayResult:
    passband_received: np.ndarray
    sample_rate_hz: float
    diagnostics: dict[str, Any]


def passband_occupancy(
    waveform: np.ndarray,
    sample_rate_hz: float,
    carrier_hz: float,
    bandwidth_hz: float,
) -> dict[str, float]:
    signal = np.asarray(waveform, dtype=float)
    nperseg = min(4096, len(signal))
    frequency, density = welch(signal, fs=sample_rate_hz, nperseg=nperseg, scaling="spectrum")
    band = (frequency >= carrier_hz - bandwidth_hz / 2) & (
        frequency <= carrier_hz + bandwidth_hz / 2
    )
    total = float(density.sum())
    fraction = float(density[band].sum() / total) if total > 0 else 0.0
    return {
        "in_measured_band_fraction": fraction,
        "out_of_band_fraction": 1.0 - fraction,
    }


def replay_passband(
    waveform: np.ndarray,
    sample_rate_hz: float,
    channel_path: str | Path,
    *,
    receiver_indices: Sequence[int] = (0,),
    start_index: int | None = None,
    noise_path: str | Path | None = None,
    post_channel_snr_db: float | None = None,
    seed: int = 42,
    measured_bandwidth_hz: float | None = None,
) -> ReplayResult:
    """Replay a real passband waveform, applying tracking exactly once."""

    raw = np.asarray(waveform)
    if np.iscomplexobj(raw):
        raise ValueError("replay requires a real passband waveform; modulate complex JSCC symbols first")
    signal = raw.astype(float)
    if signal.ndim != 1 or signal.size < 2 or not np.isfinite(signal).all():
        raise ValueError("waveform must be a finite one-dimensional real array")
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    channel_info = inspect_channel(channel_path)
    if not channel_info["valid"]:
        raise ValueError("measured channel metadata failed validation")
    carrier = channel_info["carrier_hz"]
    codename = (channel_info.get("meta") or {}).get("codename")
    bandwidth = measured_bandwidth_hz if measured_bandwidth_hz is not None else (
        12_500.0 if codename == "black" else None)
    if (bandwidth is None or not math.isfinite(bandwidth) or not 0 < bandwidth <= channel_info["fs_delay_hz"]
            or not 0 < carrier - bandwidth / 2 < carrier + bandwidth / 2 < sample_rate_hz / 2):
        raise ValueError("Specify a documented effective passband wholly inside the input Nyquist limits")
    indices = tuple(receiver_indices)
    if (not indices or len(set(indices)) != len(indices)
            or any(int(i) != i or not 0 <= i < channel_info["receiver_count"] for i in indices)):
        raise ValueError("receiver indices must be distinct valid zero-based array indices")
    fs_delay = channel_info["fs_delay_hz"]
    ratio = Fraction(fs_delay / sample_rate_hz).limit_denominator()
    convolution_span = math.ceil(len(signal) * ratio.numerator / ratio.denominator) + channel_info["delay_tap_count"]
    last_snapshot = math.floor((channel_info["snapshot_count"] - 1) * fs_delay / channel_info["fs_time_hz"])
    max_start = last_snapshot + 1 - convolution_span
    if max_start < 0 or (start_index is not None and
                         (int(start_index) != start_index or not 0 <= start_index <= max_start)):
        raise ValueError("waveform and delay guard do not fit the channel record at this start index")
    start = int(start_index) if start_index is not None else int(np.random.default_rng(seed).integers(max_start + 1))
    occupancy = passband_occupancy(signal, sample_rate_hz, carrier, bandwidth)
    if occupancy["in_measured_band_fraction"] < .95:
        raise ValueError("at least 95% of waveform spectral power must fall inside the declared measured passband")
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        with open_channel(channel_path) as channel:
            buffer = 0
            if "phi_hat" in channel:
                tracking = np.asarray(channel["phi_hat"][start:start + convolution_span])[:, list(indices)]
                drift = (tracking - tracking[0]) * fs_delay / (2 * np.pi * carrier)
                buffer = max(0, math.ceil(-float(drift.min())))
                if start + convolution_span + buffer > last_snapshot + 1:
                    raise ValueError("waveform plus phase-tracking delay guard exceeds the record")
            received = official_replay(
                signal,
                float(sample_rate_hz),
                [int(i) for i in indices],
                channel,
                start=start,
            )
    finally:
        np.random.set_state(state)

    diagnostics: dict[str, Any] = {
        "backend": "official_uwa_channels.replay",
        "channel_file": str(Path(channel_path).resolve()),
        "receiver_indices": list(receiver_indices),
        "start_index": start,
        "start_index_rate_hz": fs_delay,
        "declared_bandwidth_hz": bandwidth,
        "recording_duration_s": channel_info["duration_s"],
        "waveform_duration_s": len(signal) / sample_rate_hz,
        "waveform_passband_occupancy": occupancy,
        "delay_tracking_buffer_delay_samples": buffer,
        "status": "EXPERIMENTAL / NOT VALIDATED",
        "tracking_mode": channel_info["tracking_mode"],
        "tracking_application": (
            "Applied once inside official replay; caller did not pre-apply phi_hat/theta_hat/f_resamp."
        ),
        "post_channel_snr_db": None,
        "snr_origin": "unavailable_without_controlled_noise_scaling",
    }
    if post_channel_snr_db is not None:
        if not math.isfinite(post_channel_snr_db):
            raise ValueError("post_channel_snr_db must be finite")
        if noise_path is None:
            raise ValueError("noise_path is required when post_channel_snr_db is requested")
        noise_info = inspect_noise(noise_path)
        if not noise_info["valid"] or not math.isclose(noise_info["carrier_hz"], carrier):
            raise ValueError("noise model validity or carrier is incompatible with the channel")
        if not math.isclose(noise_info["alpha"], 2.0):
            raise ValueError("finite-variance SNR calibration is unavailable for alpha-stable noise with alpha < 2")
        noise = generate_noise(
            noise_path,
            received.shape,
            sample_rate_hz,
            receiver_indices,
            seed=seed + 1,
        )
        signal_power = np.mean(received**2, axis=0)
        noise_power = np.mean(noise**2, axis=0)
        scale = np.sqrt(
            signal_power / np.maximum(noise_power, np.finfo(float).tiny)
            / 10.0 ** (post_channel_snr_db / 10.0)
        )
        received = received + noise * scale[None, :]
        diagnostics.update(
            {
                "noise_file": str(Path(noise_path).resolve()),
                "noise_alpha": noise_info["alpha"],
                "post_channel_snr_db": float(post_channel_snr_db),
                "snr_origin": "controlled_assumption_after_measured_channel",
                "noise_scale_per_receiver": scale.tolist(),
            }
        )
    return ReplayResult(np.asarray(received), float(sample_rate_hz), diagnostics)


def _instantaneous_pdp_peak(channel: Any, start_index: int, fs_delay: float, fs_time: float) -> int:
    snapshot = int(round(start_index * fs_time / fs_delay))
    snapshot = max(0, min(snapshot, channel["h_hat"].shape[0] - 1))
    block = channel["h_hat"][snapshot : snapshot + 1, :, :]
    if getattr(block.dtype, "names", None):
        complex_block = block["real"] + 1j * block["imag"]
    else:  # pragma: no cover - official loader normally exposes compound data
        complex_block = np.asarray(block)
    pdp = np.mean(np.abs(complex_block) ** 2, axis=(0, 1))
    return int(np.argmax(pdp))


def replay_complex_symbols(
    symbols: np.ndarray,
    channel_path: str | Path,
    *,
    symbol_rate: float,
    sample_rate_hz: float,
    receiver_index: int = 0,
    start_index: int = 0,
    measured_bandwidth_hz: float | None = None,
    noise_path: str | Path | None = None,
    post_channel_snr_db: float | None = None,
    automatic_gain_control: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluation helper for one vector of complex JSCC symbols.

    Polyphase interpolation creates a band-limited complex waveform, which is
    upconverted to a real passband signal.  The received waveform is coherently
    downconverted, low-pass filtered and sampled after an oracle alignment to
    the strongest instantaneous PDP tap.  This oracle timing is reported and
    must not be confused with a deployable synchronizer/equalizer.
    """

    z = np.asarray(symbols)
    if z.ndim != 1 or not np.iscomplexobj(z) or z.size < 2:
        raise ValueError("symbols must be a one-dimensional complex array")
    if min(symbol_rate, sample_rate_hz) <= 0:
        raise ValueError("rates must be positive")
    samples_per_symbol = sample_rate_hz / symbol_rate
    rounded_sps = int(round(samples_per_symbol))
    if rounded_sps < 2 or not math.isclose(samples_per_symbol, rounded_sps, abs_tol=1e-9):
        raise ValueError("sample_rate_hz/symbol_rate must be an integer of at least two")
    channel_info = inspect_channel(channel_path)
    carrier = float(channel_info["carrier_hz"])
    if carrier + symbol_rate / 2 >= sample_rate_hz / 2:
        raise ValueError("sample rate is too low for the upconverted JSCC waveform")
    if measured_bandwidth_hz is not None and symbol_rate > measured_bandwidth_hz:
        raise ValueError("symbol rate exceeds measured acoustic bandwidth")

    complex_baseband = resample_poly(z, rounded_sps, 1)
    time = np.arange(len(complex_baseband)) / sample_rate_hz
    passband = 2.0 * np.real(complex_baseband * np.exp(2j * np.pi * carrier * time))
    occupancy = (
        passband_occupancy(passband, sample_rate_hz, carrier, measured_bandwidth_hz)
        if measured_bandwidth_hz is not None else None
    )
    replayed = replay_passband(
        passband,
        sample_rate_hz,
        channel_path,
        receiver_indices=[receiver_index],
        start_index=start_index,
        noise_path=noise_path,
        post_channel_snr_db=post_channel_snr_db,
        seed=seed,
        measured_bandwidth_hz=measured_bandwidth_hz,
    )
    received_passband = replayed.passband_received[:, 0]
    receive_time = np.arange(len(received_passband)) / sample_rate_hz
    mixed = received_passband * np.exp(-2j * np.pi * carrier * receive_time)
    received_symbols_all = resample_poly(mixed, 1, rounded_sps)
    with open_channel(channel_path) as channel:
        fs_delay = float(np.asarray(channel["params"]["fs_delay"]).reshape(-1)[0])
        fs_time = float(np.asarray(channel["params"]["fs_time"]).reshape(-1)[0])
        peak_tap = _instantaneous_pdp_peak(channel, start_index, fs_delay, fs_time)
    oracle_offset = int(round(peak_tap * symbol_rate / fs_delay))
    end = oracle_offset + len(z)
    if end > len(received_symbols_all):
        received_symbols_all = np.pad(received_symbols_all, (0, end - len(received_symbols_all)))
    recovered = received_symbols_all[oracle_offset:end]
    agc_scale = 1.0
    if automatic_gain_control:
        transmit_rms = math.sqrt(float(np.mean(np.abs(z) ** 2)))
        receive_rms = math.sqrt(float(np.mean(np.abs(recovered) ** 2)))
        if receive_rms > np.finfo(float).tiny:
            agc_scale = transmit_rms / receive_rms
            recovered = recovered * agc_scale
    diagnostics = {
        **replayed.diagnostics,
        "bridge": "polyphase interpolation -> real passband -> official replay -> coherent downconversion",
        "symbol_rate": symbol_rate,
        "sample_rate_hz": sample_rate_hz,
        "samples_per_symbol": rounded_sps,
        "carrier_hz_from_channel_metadata": carrier,
        "measured_band_occupancy": occupancy,
        "oracle_peak_tap": peak_tap,
        "oracle_symbol_offset": oracle_offset,
        "oracle_synchronization": True,
        "equalization": False,
        "automatic_gain_control": automatic_gain_control,
        "agc_scale": agc_scale,
        "differentiable": False,
        "training_supported": False,
        "limitations": [
            "Oracle strongest-tap timing is not a deployable synchronizer.",
            "No channel equalizer or diversity combiner is applied.",
            "Polyphase interpolation is a reference pulse-shaping approximation, not a modem waveform.",
            "AGC removes normalized gain variation; absolute path loss is unavailable in h_hat.",
        ],
    }
    return recovered, diagnostics

