"""Power-delay and delay-dispersion metrics for time-varying measured CIRs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from analysis.provenance import ParameterRecord, ValueOrigin, jsonable


@dataclass(frozen=True)
class NoiseFloorPolicy:
    """Robust significance rule applied independently to each CIR snapshot."""

    lower_quantile: float = 0.25
    noise_margin_db: float = 6.0
    peak_relative_limit_db: float = -30.0

    def validate(self) -> None:
        if not 0 < self.lower_quantile < 0.5:
            raise ValueError("lower_quantile must lie in (0, 0.5)")
        if self.noise_margin_db < 0:
            raise ValueError("noise_margin_db must be nonnegative")
        if self.peak_relative_limit_db >= 0:
            raise ValueError("peak_relative_limit_db must be negative")


@dataclass
class DelayMetrics:
    delay_s: np.ndarray
    pdp: np.ndarray
    noise_floor_power: np.ndarray
    threshold_power: np.ndarray
    valid: np.ndarray
    mean_excess_delay_s: np.ndarray
    rms_delay_spread_s: np.ndarray
    maximum_significant_delay_s: np.ndarray
    first_significant_delay_s: np.ndarray
    last_significant_delay_s: np.ndarray
    significant_tap_count: np.ndarray


def _validate_cir(h: np.ndarray, fs_delay_hz: float) -> np.ndarray:
    array = np.asarray(h)
    if array.ndim != 3 or not np.iscomplexobj(array):
        raise ValueError("h must be a complex array [time, receiver, delay]")
    if min(array.shape) <= 0:
        raise ValueError("h dimensions must be non-empty")
    if not np.isfinite(fs_delay_hz) or fs_delay_hz <= 0:
        raise ValueError("fs_delay_hz must be positive and finite")
    if not np.isfinite(array.real).all() or not np.isfinite(array.imag).all():
        raise ValueError("h contains non-finite samples")
    return array


def calculate_delay_metrics(
    h: np.ndarray,
    fs_delay_hz: float,
    policy: NoiseFloorPolicy | None = None,
) -> DelayMetrics:
    """Calculate noise-floor-aware RMS and maximum excess delay.

    For each ``[time, receiver]`` CIR, a noise-power estimate is obtained from
    the lower power quantile under the exponential-power approximation.  Tap
    power is noise-subtracted and retained only if it clears both a noise-floor
    margin and a peak-relative limit.  This avoids treating the full stored
    delay window as propagation support.
    """

    h = _validate_cir(h, fs_delay_hz)
    policy = policy or NoiseFloorPolicy()
    policy.validate()
    power = np.abs(h) ** 2
    q = np.quantile(power, policy.lower_quantile, axis=-1)
    exponential_quantile_factor = -math.log(1.0 - policy.lower_quantile)
    floor = q / exponential_quantile_factor
    peak = np.max(power, axis=-1)
    noise_threshold = floor * 10.0 ** (policy.noise_margin_db / 10.0)
    peak_threshold = peak * 10.0 ** (policy.peak_relative_limit_db / 10.0)
    threshold = np.maximum(noise_threshold, peak_threshold)
    significant = (power >= threshold[..., None]) & (power > floor[..., None]) & (power > 0)
    corrected = np.maximum(power - floor[..., None], 0.0) * significant
    weight = corrected.sum(axis=-1)
    valid = (weight > np.finfo(float).tiny) & significant.any(axis=-1)
    delay_s = np.arange(h.shape[-1], dtype=float) / float(fs_delay_hz)

    weighted_delay = np.sum(corrected * delay_s, axis=-1)
    mean_delay = np.full(weight.shape, np.nan, dtype=float)
    np.divide(weighted_delay, weight, out=mean_delay, where=valid)
    variance_numerator = np.sum(
        corrected * (delay_s - mean_delay[..., None]) ** 2,
        axis=-1,
    )
    variance = np.full(weight.shape, np.nan, dtype=float)
    np.divide(variance_numerator, weight, out=variance, where=valid)
    rms = np.sqrt(np.maximum(variance, 0.0))

    tap_indices = np.arange(h.shape[-1])
    first_index = np.where(significant, tap_indices, h.shape[-1]).min(axis=-1)
    last_index = np.where(significant, tap_indices, -1).max(axis=-1)
    first = np.where(valid, first_index / fs_delay_hz, np.nan)
    last = np.where(valid, last_index / fs_delay_hz, np.nan)
    maximum = np.where(valid, last - first, np.nan)

    return DelayMetrics(
        delay_s=delay_s,
        pdp=power.mean(axis=(0, 1)),
        noise_floor_power=floor,
        threshold_power=threshold,
        valid=valid,
        mean_excess_delay_s=mean_delay,
        rms_delay_spread_s=rms,
        maximum_significant_delay_s=maximum,
        first_significant_delay_s=first,
        last_significant_delay_s=last,
        significant_tap_count=significant.sum(axis=-1),
    )


def block_bootstrap_mean_ci(
    values: np.ndarray,
    fs_time_hz: float,
    *,
    confidence: float = 0.95,
    block_seconds: float = 1.0,
    resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """CI for a time-correlated ``[time, receiver]`` metric.

    Whole contiguous time blocks are resampled.  Receiver values inside a
    block remain together, so individual consecutive snapshots are not
    misrepresented as independent measurements.
    """

    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or fs_time_hz <= 0 or block_seconds <= 0:
        raise ValueError("values must be [time, receiver] and rates must be positive")
    block_length = max(1, int(round(fs_time_hz * block_seconds)))
    blocks: list[float] = []
    for start in range(0, array.shape[0], block_length):
        block = array[start : start + block_length]
        finite = block[np.isfinite(block)]
        if finite.size:
            blocks.append(float(finite.mean()))
    if len(blocks) < 2:
        return None
    rng = np.random.default_rng(seed)
    block_array = np.asarray(blocks)
    draws = rng.choice(block_array, size=(resamples, len(blocks)), replace=True).mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(draws, tail)), float(np.quantile(draws, 1.0 - tail))


def distribution_summary(
    values: np.ndarray,
    *,
    fs_time_hz: float | None = None,
    block_seconds: float = 1.0,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if not finite.size:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "p05": None,
            "median": None,
            "p95": None,
            "mean_ci95": None,
        }
    ci = None
    if fs_time_hz is not None:
        ci = block_bootstrap_mean_ci(
            array,
            fs_time_hz,
            block_seconds=block_seconds,
        )
    return {
        "count": int(finite.size),
        "mean": float(finite.mean()),
        "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "p05": float(np.quantile(finite, 0.05)),
        "median": float(np.median(finite)),
        "p95": float(np.quantile(finite, 0.95)),
        "minimum": float(finite.min()),
        "maximum": float(finite.max()),
        "mean_ci95": list(ci) if ci else None,
        "ci_method": (
            f"{block_seconds:g}-second contiguous-block bootstrap; snapshots within blocks retained"
            if ci else "insufficient time blocks"
        ),
    }


def representative_taps(
    h: np.ndarray,
    fs_delay_hz: float,
    *,
    maximum_taps: int = 5,
    relative_limit_db: float = -25.0,
) -> list[dict[str, float]]:
    """Extract a compact PDP approximation, not a claim of physical rays."""

    h = _validate_cir(h, fs_delay_hz)
    if maximum_taps < 1 or relative_limit_db >= 0:
        raise ValueError("maximum_taps must be positive and relative_limit_db negative")
    pdp = np.mean(np.abs(h) ** 2, axis=(0, 1))
    if pdp.max() <= 0:
        return []
    peak_indices, _ = find_peaks(pdp)
    peak_indices = np.unique(np.concatenate((peak_indices, [int(np.argmax(pdp))])))
    limit = pdp.max() * 10.0 ** (relative_limit_db / 10.0)
    peak_indices = peak_indices[pdp[peak_indices] >= limit]
    if peak_indices.size == 0:
        peak_indices = np.array([int(np.argmax(pdp))])
    strongest = peak_indices[np.argsort(pdp[peak_indices])[-maximum_taps:]]
    strongest.sort()
    reference_delay = strongest[0]
    reference_power = float(pdp[strongest].max())
    taps: list[dict[str, float]] = []
    for index in strongest:
        samples = h[:, :, index].reshape(-1)
        nonzero = np.abs(samples) > np.finfo(float).tiny
        unit = samples[nonzero] / np.abs(samples[nonzero])
        mean_unit = unit.mean() if unit.size else 0j
        taps.append(
            {
                "tap_index": int(index),
                "absolute_delay_s": float(index / fs_delay_hz),
                "relative_delay_s": float((index - reference_delay) / fs_delay_hz),
                "relative_amplitude": float(math.sqrt(pdp[index] / reference_power)),
                "pdp_relative_db": float(10.0 * np.log10(pdp[index] / reference_power)),
                "circular_mean_phase_rad": float(np.angle(mean_unit)),
                "phase_resultant_length": float(abs(mean_unit)),
            }
        )
    return taps


def coherence_bandwidth_from_pdp(
    pdp: np.ndarray,
    fs_delay_hz: float,
    *,
    correlation_levels: tuple[float, ...] = (0.9, 0.5),
    frequency_points: int = 4096,
    max_separation_hz: float | None = None,
) -> dict[str, Any]:
    """First frequency separation where normalized frequency correlation falls below a level."""

    power = np.asarray(pdp, dtype=float)
    if power.ndim != 1 or power.size < 2 or np.any(power < 0) or power.sum() <= 0:
        raise ValueError("pdp must be a nonnegative one-dimensional power profile")
    if fs_delay_hz <= 0 or frequency_points < 32:
        raise ValueError("invalid fs_delay_hz or frequency_points")
    delay = np.arange(power.size) / fs_delay_hz
    limit = fs_delay_hz / 2.0 if max_separation_hz is None else min(fs_delay_hz / 2.0, max_separation_hz)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("frequency separation limit must be positive and finite")
    separation = np.linspace(0.0, limit, frequency_points)
    # Chunking bounds memory for long measured delay windows.
    correlation = np.empty_like(separation)
    for start in range(0, separation.size, 512):
        block = separation[start : start + 512]
        response = np.exp(-2j * np.pi * block[:, None] * delay[None, :]) @ power
        correlation[start : start + len(block)] = np.abs(response) / power.sum()
    crossings: dict[str, float | None] = {}
    for level in correlation_levels:
        below = np.flatnonzero(correlation <= level)
        crossings[f"bc_at_{level:g}_hz"] = float(separation[below[0]]) if below.size else None
    return {
        **crossings,
        "frequency_separation_hz": separation,
        "correlation_magnitude": correlation,
        "definition": "first |R_H(delta_f)| crossing computed as Fourier transform of average PDP",
    }


def analyze_delay_domain(
    h: np.ndarray,
    fs_delay_hz: float,
    fs_time_hz: float,
    policy: NoiseFloorPolicy | None = None,
) -> tuple[dict[str, Any], DelayMetrics]:
    metrics = calculate_delay_metrics(h, fs_delay_hz, policy)
    rms = distribution_summary(metrics.rms_delay_spread_s, fs_time_hz=fs_time_hz)
    maximum = distribution_summary(
        metrics.maximum_significant_delay_s,
        fs_time_hz=fs_time_hz,
    )
    mean_delay = distribution_summary(metrics.mean_excess_delay_s, fs_time_hz=fs_time_hz)
    taps = representative_taps(h, fs_delay_hz)
    coherence = coherence_bandwidth_from_pdp(metrics.pdp, fs_delay_hz)
    policy = policy or NoiseFloorPolicy()
    result = {
        "rms_delay_spread_s": rms,
        "maximum_significant_delay_s": maximum,
        "mean_excess_delay_s": mean_delay,
        "valid_snapshot_fraction": float(metrics.valid.mean()),
        "pdp_power": metrics.pdp,
        "delay_s": metrics.delay_s,
        "representative_taps": taps,
        "coherence_bandwidth": coherence,
        "noise_floor_policy": {
            "lower_quantile": policy.lower_quantile,
            "noise_margin_db": policy.noise_margin_db,
            "peak_relative_limit_db": policy.peak_relative_limit_db,
            "formula": (
                "P_corrected=max(|h|^2-P_floor,0); significant if |h|^2 >= "
                "max(P_floor*10^(margin/10), P_peak*10^(relative_limit/10)); "
                "tau_rms=sqrt(sum(P*(tau-tau_bar)^2)/sum(P))"
            ),
        },
        "maximum_delay_definition": "last significant tap minus first significant tap",
        "representative_tap_warning": (
            "PDP peaks are a compact synthetic approximation and are not identified physical rays. "
            "Circular phase means with low resultant length are unreliable."
        ),
    }
    return jsonable(result), metrics


def delay_parameter_records(result: dict[str, Any], source: str) -> list[dict[str, Any]]:
    rms = result["rms_delay_spread_s"]
    maximum = result["maximum_significant_delay_s"]
    coherence = result["coherence_bandwidth"]
    records = [
        ParameterRecord(
            "RMS Delay Spread",
            {key: rms[key] for key in ("median", "p05", "p95", "mean", "std", "mean_ci95")},
            "s",
            ValueOrigin.MEASURED_CALCULATED,
            "high" if result["valid_snapshot_fraction"] > 0.95 else "medium",
            source,
            result["noise_floor_policy"]["formula"],
            "Distribution includes correlated time snapshots; CI uses contiguous blocks.",
        ),
        ParameterRecord(
            "Maximum Significant Delay",
            {key: maximum[key] for key in ("median", "p05", "p95", "mean", "std")},
            "s",
            ValueOrigin.MEASURED_CALCULATED,
            "medium",
            source,
            result["maximum_delay_definition"],
            "Threshold-dependent; inspect the stored noise-floor policy.",
        ),
        ParameterRecord(
            "Coherence Bandwidth (|R|<=0.5)",
            coherence.get("bc_at_0.5_hz"),
            "Hz",
            ValueOrigin.MEASURED_CALCULATED,
            "medium",
            source,
            coherence["definition"],
            "First crossing of the average-PDP correlation; not a universal 3 dB bandwidth.",
        ),
        ParameterRecord(
            "Path Gain / Phase",
            result["representative_taps"],
            "relative amplitude, rad",
            ValueOrigin.MEASURED_CALCULATED,
            "medium",
            source,
            "Strong peaks of time/receiver-averaged PDP and circular phase statistics.",
            result["representative_tap_warning"],
        ),
    ]
    return [record.to_dict() for record in records]

