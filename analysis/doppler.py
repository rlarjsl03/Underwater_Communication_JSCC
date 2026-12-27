"""Doppler spectrum and temporal-correlation analysis for measured TVIRs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import welch

from analysis.provenance import ParameterRecord, ValueOrigin, jsonable


def _validate(h: np.ndarray, fs_time_hz: float) -> np.ndarray:
    h = np.asarray(h)
    if h.ndim != 3 or not np.iscomplexobj(h):
        raise ValueError("h must be complex [time, receiver, delay]")
    if h.shape[0] < 8:
        raise ValueError("at least eight time snapshots are required for Doppler analysis")
    if fs_time_hz <= 0 or not np.isfinite(fs_time_hz):
        raise ValueError("fs_time_hz must be positive")
    return h


def _regularize_time_axis(
    h: np.ndarray,
    fs_time_hz: float,
    snapshot_indices: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    if snapshot_indices is None:
        times = np.arange(h.shape[0]) / fs_time_hz
    else:
        indices = np.asarray(snapshot_indices, dtype=float)
        if indices.ndim != 1 or len(indices) != h.shape[0] or np.any(np.diff(indices) <= 0):
            raise ValueError("snapshot_indices must be a strictly increasing index per h snapshot")
        times = indices / fs_time_hz
    intervals = np.diff(times)
    regular = bool(np.allclose(intervals, intervals[0], rtol=1e-5, atol=1e-10))
    effective_rate = 1.0 / float(np.mean(intervals))
    if regular:
        return h, times, effective_rate, False
    uniform_time = np.linspace(times[0], times[-1], len(times))
    restored = np.empty_like(h)
    for receiver in range(h.shape[1]):
        for tap in range(h.shape[2]):
            restored[:, receiver, tap] = np.interp(
                uniform_time, times, h[:, receiver, tap].real
            ) + 1j * np.interp(uniform_time, times, h[:, receiver, tap].imag)
    return restored, uniform_time, 1.0 / (uniform_time[1] - uniform_time[0]), True


def _phase_at_times(
    phase_rad: np.ndarray,
    phase_sample_rate_hz: float,
    times_s: np.ndarray,
) -> np.ndarray:
    phase = np.asarray(phase_rad, dtype=float)
    if phase.ndim != 2 or phase.shape[0] < 2:
        raise ValueError("tracking phase must be [time, receiver]")
    if phase_sample_rate_hz <= 0:
        raise ValueError("tracking phase sample rate must be positive")
    source_time = np.arange(phase.shape[0]) / phase_sample_rate_hz
    output = np.empty((len(times_s), phase.shape[1]), dtype=float)
    for receiver in range(phase.shape[1]):
        unwrapped = np.unwrap(phase[:, receiver])
        output[:, receiver] = np.interp(times_s, source_time, unwrapped)
    return output


def restore_common_phase_once(
    h: np.ndarray,
    times_s: np.ndarray,
    *,
    phase_rad: np.ndarray | None,
    phase_sample_rate_hz: float | None,
    carrier_hz: float,
    f_resamp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Restore phase terms once, but deliberately do not shift delay taps.

    For a ``phi_hat`` file this provides a tractable Doppler view of the common
    phase.  It is not a replacement for official ``unpack`` because the delay
    drift encoded by ``phi_hat`` is not interpolated here.
    """

    phase_at_h = None
    if phase_rad is not None:
        if phase_sample_rate_hz is None:
            raise ValueError("phase_sample_rate_hz is required with phase_rad")
        phase_at_h = _phase_at_times(phase_rad, phase_sample_rate_hz, times_s)
    if f_resamp is not None:
        factors = np.asarray(f_resamp, dtype=float).reshape(-1)
        if factors.size == 1:
            factors = np.repeat(factors, h.shape[1])
        if factors.size != h.shape[1] or np.any(factors <= 0):
            raise ValueError("f_resamp must be scalar or one positive value per receiver")
        ramp = (
            (1.0 / factors[None, :] - 1.0)
            * 2.0
            * np.pi
            * carrier_hz
            * times_s[:, None]
        )
        phase_at_h = ramp if phase_at_h is None else phase_at_h + ramp
    if phase_at_h is None:
        return h.copy(), None
    return h * np.exp(1j * phase_at_h[:, :, None]), phase_at_h


def _strong_component_series(h: np.ndarray, taps_per_receiver: int = 3) -> np.ndarray:
    if taps_per_receiver < 1:
        raise ValueError("taps_per_receiver must be positive")
    components: list[np.ndarray] = []
    average_power = np.mean(np.abs(h) ** 2, axis=0)
    for receiver in range(h.shape[1]):
        count = min(taps_per_receiver, h.shape[2])
        indices = np.argpartition(average_power[receiver], -count)[-count:]
        for tap in indices:
            components.append(h[:, receiver, tap])
    return np.stack(components, axis=1)


def doppler_spectrum(
    series: np.ndarray,
    fs_time_hz: float,
    *,
    moment_floor_db: float = -30.0,
    segment_samples: int | None = None,
) -> dict[str, Any]:
    values = np.asarray(series)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not np.iscomplexobj(values) or values.shape[0] < 8:
        raise ValueError("series must be complex [time, component]")
    if not np.isfinite(fs_time_hz) or fs_time_hz <= 0:
        raise ValueError("fs_time_hz must be finite and positive")
    nperseg = min(1024, values.shape[0]) if segment_samples is None else segment_samples
    if not isinstance(nperseg, (int, np.integer)) or not 8 <= nperseg <= values.shape[0]:
        raise ValueError("Welch segment_samples must be between eight and the number of snapshots")
    frequency, density = welch(
        values,
        fs=fs_time_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
        return_onesided=False,
        scaling="density",
        axis=0,
    )
    frequency = np.fft.fftshift(frequency)
    density = np.fft.fftshift(density, axes=0).mean(axis=1).real
    density = np.maximum(density, 0.0)
    if density.sum() <= 0:
        raise ValueError("Doppler spectrum has zero energy")
    support = density >= density.max() * 10.0 ** (moment_floor_db / 10.0)
    weights = density * support
    centroid = float(np.sum(frequency * weights) / np.sum(weights))
    spread = float(
        np.sqrt(np.sum((frequency - centroid) ** 2 * weights) / np.sum(weights))
    )
    resolution = fs_time_hz / nperseg
    return {
        "frequency_hz": frequency,
        "psd": density / np.trapezoid(density, frequency),
        "centroid_hz": centroid,
        "spread_rms_hz": spread,
        "frequency_resolution_hz": resolution,
        "welch_segment_samples": int(nperseg),
        "nyquist_hz": fs_time_hz / 2.0,
        "moment_floor_db": moment_floor_db,
        "definition": (
            "RMS second central moment of Welch PSD over bins within "
            f"{abs(moment_floor_db):g} dB of its peak"
        ),
    }


def temporal_correlation(
    series: np.ndarray,
    fs_time_hz: float,
    *,
    threshold: float = 0.5,
    maximum_lag_seconds: float = 20.0,
) -> dict[str, Any]:
    """Average non-mean-subtracted complex channel autocorrelation."""

    values = np.asarray(series)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not np.iscomplexobj(values):
        raise ValueError("series must be complex [time, component]")
    if not 0 < threshold < 1 or maximum_lag_seconds <= 0:
        raise ValueError("invalid temporal-correlation settings")
    n = values.shape[0]
    nfft = 1 << (2 * n - 1).bit_length()
    transform = np.fft.fft(values, n=nfft, axis=0)
    autocorrelation = np.fft.ifft(transform * np.conj(transform), axis=0)[:n]
    unbiased = autocorrelation / np.arange(n, 0, -1)[:, None]
    combined = unbiased.mean(axis=1)
    normalizer = max(abs(combined[0]), np.finfo(float).tiny)
    normalized = combined / normalizer
    maximum_lag = min(n - 1, int(round(maximum_lag_seconds * fs_time_hz)))
    normalized = np.abs(normalized[: maximum_lag + 1])
    lags = np.arange(len(normalized)) / fs_time_hz
    below = np.flatnonzero(normalized <= threshold)
    crossing = float(lags[below[0]]) if below.size else None
    return {
        "lag_s": lags,
        "correlation_magnitude": normalized,
        "threshold": threshold,
        "coherence_time_s": crossing,
        "censored": crossing is None,
        "lower_bound_s": float(lags[-1]) if crossing is None else None,
        "definition": (
            "first lag where magnitude of non-mean-subtracted channel autocorrelation "
            f"is <= {threshold:g}"
        ),
    }


def phase_frequency_statistics(
    phase_rad: np.ndarray | None,
    sample_rate_hz: float | None,
    *,
    f_resamp: np.ndarray | None = None,
    carrier_hz: float | None = None,
) -> dict[str, Any] | None:
    if phase_rad is None and f_resamp is None:
        return None
    trajectories: list[np.ndarray] = []
    if phase_rad is not None:
        if sample_rate_hz is None or sample_rate_hz <= 0:
            raise ValueError("positive phase sample rate is required")
        phase = np.asarray(phase_rad, dtype=float)
        if phase.ndim != 2 or phase.shape[0] < 2:
            raise ValueError("phase_rad must be [time, receiver]")
        frequency = np.diff(np.unwrap(phase, axis=0), axis=0) * sample_rate_hz / (2 * np.pi)
        trajectories.append(frequency)
    if f_resamp is not None:
        if carrier_hz is None or carrier_hz <= 0:
            raise ValueError("carrier_hz is required for f_resamp")
        factors = np.asarray(f_resamp, dtype=float).reshape(-1)
        constant = (1.0 / factors - 1.0) * carrier_hz
        if trajectories:
            trajectories[0] = trajectories[0] + constant[None, :]
        else:
            trajectories.append(constant[None, :])
    all_values = np.concatenate([item.reshape(-1) for item in trajectories])
    return {
        "median_hz": float(np.median(all_values)),
        "p05_hz": float(np.quantile(all_values, 0.05)),
        "p95_hz": float(np.quantile(all_values, 0.95)),
        "mean_hz": float(all_values.mean()),
        "std_hz": float(all_values.std(ddof=1)) if all_values.size > 1 else 0.0,
        "minimum_hz": float(all_values.min()),
        "maximum_hz": float(all_values.max()),
        "definition": "instantaneous common phase rate (1/2pi)*d phase/dt, including f_resamp ramp",
    }


def analyze_doppler_domain(
    h: np.ndarray,
    fs_time_hz: float,
    carrier_hz: float,
    *,
    snapshot_indices: np.ndarray | None = None,
    tracking_name: str | None = None,
    tracking_phase_rad: np.ndarray | None = None,
    tracking_sample_rate_hz: float | None = None,
    f_resamp: np.ndarray | None = None,
) -> dict[str, Any]:
    h = _validate(h, fs_time_hz)
    regular_h, times, effective_rate, interpolated = _regularize_time_axis(
        h, fs_time_hz, snapshot_indices
    )
    restored, phase_at_h = restore_common_phase_once(
        regular_h,
        times,
        phase_rad=tracking_phase_rad,
        phase_sample_rate_hz=tracking_sample_rate_hz,
        carrier_hz=carrier_hz,
        f_resamp=f_resamp,
    )
    components = _strong_component_series(restored)
    spectrum = doppler_spectrum(components, effective_rate)
    correlation = temporal_correlation(components, effective_rate)
    phase_stats = phase_frequency_statistics(
        tracking_phase_rad,
        tracking_sample_rate_hz,
        f_resamp=f_resamp,
        carrier_hz=carrier_hz,
    )
    spread = spectrum["spread_rms_hz"]
    heuristic = 1.0 / (2.0 * spread) if spread > 0 else None
    return jsonable(
        {
            "doppler_spectrum": spectrum,
            "temporal_correlation": correlation,
            "common_phase_frequency": phase_stats,
            "coherence_time_from_doppler_s": heuristic,
            "coherence_time_from_doppler_origin": "estimated",
            "effective_cir_sample_rate_hz": effective_rate,
            "time_axis_interpolated": interpolated,
            "tracking_field": tracking_name,
            "phase_application": (
                "tracking phase and f_resamp phase ramp applied exactly once for temporal analysis"
                if phase_at_h is not None
                else "no separate phase field or f_resamp was present"
            ),
            "delay_drift_application": (
                "not reinserted in Doppler shortcut; use official unpack for a full phi_hat reconstruction"
                if tracking_name == "phi_hat"
                else "delay drift remains in h_hat" if tracking_name == "theta_hat" else "none declared"
            ),
            "limitations": [
                "Doppler PSD uses the strongest stored CIR taps and the common tracking phase.",
                "A finite record and Welch window limit frequency resolution.",
                "For phi_hat, this temporal shortcut restores phase but does not shift the delay axis.",
                "Wideband Doppler scaling is represented only when f_resamp metadata exists.",
            ],
        }
    )


def doppler_parameter_records(result: dict[str, Any], source: str) -> list[dict[str, Any]]:
    spectrum = result["doppler_spectrum"]
    correlation = result["temporal_correlation"]
    records = [
        ParameterRecord(
            "Doppler Spread",
            spectrum["spread_rms_hz"],
            "Hz RMS",
            ValueOrigin.MEASURED_CALCULATED,
            "medium",
            source,
            spectrum["definition"],
            "; ".join(result["limitations"]),
        ),
        ParameterRecord(
            "Coherence Time",
            correlation["coherence_time_s"],
            "s",
            ValueOrigin.MEASURED_CALCULATED,
            "medium" if not correlation["censored"] else "low",
            source,
            correlation["definition"],
            (
                f"No crossing in analyzed window; lower bound {correlation['lower_bound_s']} s."
                if correlation["censored"]
                else ""
            ),
        ),
        ParameterRecord(
            "Coherence Time (1/(2 Bd))",
            result["coherence_time_from_doppler_s"],
            "s",
            ValueOrigin.ESTIMATED,
            "low",
            source,
            "Tc=1/(2*RMS Doppler spread)",
            "Heuristic only; prefer the reported autocorrelation crossing.",
        ),
    ]
    if result.get("common_phase_frequency") is not None:
        records.append(
            ParameterRecord(
                "Common Phase Frequency Shift",
                result["common_phase_frequency"],
                "Hz",
                ValueOrigin.MEASURED_CALCULATED,
                "medium",
                source,
                result["common_phase_frequency"]["definition"],
                "A common phase-rate statistic is not identical to multipath Doppler spread.",
            )
        )
    return [record.to_dict() for record in records]

