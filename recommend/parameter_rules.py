"""Evidence-aware conversion from measured statistics to JSCC profiles."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from analysis.provenance import ValueOrigin, jsonable


INITIAL_ASSUMPTIONS = {
    "image_resolution": [128, 128, 3],
    "channel_uses_complex": [1024, 2048, 4096],
    "training_snr_db": 10.0,
    "snr_sweep_db": [0.0, 5.0, 10.0, 15.0, 20.0],
    "symbol_rate_symbols_per_s": 2000.0,
    "carrier_hz": 12000.0,
    "multipath_delays_ms": [0.0, 4.0, 12.0],
    "relative_path_amplitudes": [1.0, 0.55, 0.30],
    "sound_speed_mps": 1500.0,
    "origin": ValueOrigin.ASSUMPTION.value,
}


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _quantize_taps(
    taps: Sequence[dict[str, Any]],
    symbol_rate: float,
    maximum_taps: int = 5,
) -> tuple[list[float], list[float], list[str]]:
    warnings: list[str] = []
    if symbol_rate <= 0:
        raise ValueError("symbol_rate must be positive")
    combined: dict[int, float] = {}
    for tap in taps[:maximum_taps]:
        delay_s = float(tap["relative_delay_s"])
        amplitude = float(tap["relative_amplitude"])
        delay_symbols = max(0, int(round(delay_s * symbol_rate)))
        combined[delay_symbols] = math.sqrt(combined.get(delay_symbols, 0.0) ** 2 + amplitude**2)
    if not combined:
        return [0.0], [1.0], ["No representative PDP peaks were available; single-tap fallback used."]
    delays_symbols = sorted(combined)
    peak = max(combined.values())
    delays_ms = [item * 1000.0 / symbol_rate for item in delays_symbols]
    amplitudes = [combined[item] / peak for item in delays_symbols]
    if len(combined) < len(taps[:maximum_taps]):
        warnings.append("Multiple measured PDP peaks quantized to the same symbol delay and were power-combined.")
    warnings.append(
        "Differentiable starter taps are a PDP approximation quantized to integer symbol intervals; "
        "they are not a replacement for official measured replay."
    )
    return delays_ms, amplitudes, warnings


def _profile_packet_durations(channel_uses: Iterable[int], symbol_rate: float) -> dict[str, float]:
    return {str(int(uses)): float(uses) / symbol_rate for uses in channel_uses}


def _requantize_profile(
    delays_ms: Sequence[float],
    amplitudes: Sequence[float],
    symbol_rate: float,
) -> tuple[list[float], list[float]]:
    combined: dict[int, float] = {}
    for delay_ms, amplitude in zip(delays_ms, amplitudes):
        symbol_delay = max(0, int(round(float(delay_ms) * symbol_rate / 1000.0)))
        combined[symbol_delay] = math.sqrt(combined.get(symbol_delay, 0.0) ** 2 + float(amplitude) ** 2)
    peak = max(combined.values())
    symbols = sorted(combined)
    return (
        [item * 1000.0 / symbol_rate for item in symbols],
        [combined[item] / peak for item in symbols],
    )


def physical_warnings(
    *,
    carrier_hz: float,
    bandwidth_hz: float | None,
    symbol_rate: float,
    channel_uses: Sequence[int],
    delays_ms: Sequence[float],
    recording_duration_s: float | None,
    pulse_rolloff: float = 0.25,
) -> list[str]:
    warnings: list[str] = []
    if min(carrier_hz, symbol_rate) <= 0:
        warnings.append("Carrier frequency and symbol rate must be positive.")
    if bandwidth_hz is not None and symbol_rate * (1.0 + pulse_rolloff) > bandwidth_hz:
        warnings.append(
            f"Rs*(1+rolloff)={symbol_rate * (1 + pulse_rolloff):g} Hz exceeds the "
            f"measured acoustic bandwidth {bandwidth_hz:g} Hz."
        )
    if bandwidth_hz is not None and carrier_hz - bandwidth_hz / 2.0 <= 0:
        warnings.append("Selected passband reaches DC; official passband replay requires a positive lower edge.")
    maximum_delay_s = max(delays_ms, default=0.0) / 1000.0
    for uses in channel_uses:
        duration = uses / symbol_rate
        if maximum_delay_s >= duration:
            warnings.append(
                f"Maximum tap delay is not shorter than the {uses}-use frame ({duration:g} s); "
                "the starter truncates cross-frame ISI."
            )
        if recording_duration_s is not None and duration >= recording_duration_s:
            warnings.append(
                f"The {uses}-use packet duration {duration:g} s does not fit inside the "
                f"{recording_duration_s:g} s measured record."
            )
    return warnings


def build_recommendation(
    analysis: dict[str, Any] | None,
    *,
    channel_uses: Sequence[int] = (1024, 2048, 4096),
    controlled_snr_sweep_db: Sequence[float] = (0, 5, 10, 15, 20),
    training_snr_db: float = 10.0,
    requested_symbol_rate: float | None = None,
) -> dict[str, Any]:
    """Build profiles without inventing a measured profile when data are absent."""

    if any(item <= 0 for item in channel_uses):
        raise ValueError("channel uses must be positive")
    if not controlled_snr_sweep_db:
        raise ValueError("SNR sweep must not be empty")
    profiles: list[dict[str, Any]] = []
    global_warnings: list[str] = []
    profiles.append(
        {
            "name": "awgn_baseline",
            "label": "AWGN Baseline",
            "backend": "starter_differentiable",
            "mode": "awgn",
            "snr_sweep_db": [float(item) for item in controlled_snr_sweep_db],
            "training_snr_db": float(training_snr_db),
            "snr_origin": ValueOrigin.ASSUMPTION.value,
            "measured": False,
            "reason": "Controlled reference required to isolate channel-model effects.",
        }
    )

    fallback = {
        "name": "synthetic_multipath_fallback",
        "label": "Synthetic Multipath Fallback",
        "backend": "starter_differentiable",
        "mode": "random_phase_multipath",
        "symbol_rate": INITIAL_ASSUMPTIONS["symbol_rate_symbols_per_s"],
        "carrier_hz": INITIAL_ASSUMPTIONS["carrier_hz"],
        "delays_ms": deepcopy(INITIAL_ASSUMPTIONS["multipath_delays_ms"]),
        "relative_amplitudes": deepcopy(INITIAL_ASSUMPTIONS["relative_path_amplitudes"]),
        "sound_speed_mps": INITIAL_ASSUMPTIONS["sound_speed_mps"],
        "channel_uses": list(channel_uses),
        "snr_sweep_db": [float(item) for item in controlled_snr_sweep_db],
        "measured": False,
        "origin": ValueOrigin.ASSUMPTION.value,
        "reason": "Retained only for code validation or when no measured channel is available.",
    }
    profiles.append(fallback)

    measured_available = bool(
        analysis
        and analysis.get("actual_measured_channel_analyzed")
        and analysis.get("channel", {}).get("path")
        and analysis.get("delay", {}).get("rms_delay_spread_s", {}).get("median") is not None
    )
    if not measured_available:
        global_warnings.append(
            "No validated measured CIR analysis was supplied. Measured Nominal and Measured Mismatch "
            "profiles were not generated."
        )
        return jsonable(
            {
                "schema_version": 1,
                "measured_data_available": False,
                "profiles": profiles,
                "controlled_variables": {
                    "snr_sweep_db": list(controlled_snr_sweep_db),
                    "training_snr_db": training_snr_db,
                    "channel_uses": list(channel_uses),
                    "origin": ValueOrigin.ASSUMPTION.value,
                },
                "initial_assumptions": INITIAL_ASSUMPTIONS,
                "initial_assumption_assessment": "Insufficient measured data for comparison.",
                "warnings": global_warnings,
            }
        )

    assert analysis is not None
    channel = analysis["channel"]
    noise = analysis.get("noise", {}).get("metadata", analysis.get("noise")) or {}
    delay = analysis["delay"]
    doppler = analysis.get("doppler", {})
    derived = analysis.get("derived_metadata", {})
    measured_symbol_rate = derived.get("symbol_rate_symbols_per_s")
    if not _finite(measured_symbol_rate):
        measured_symbol_rate = channel["fs_delay_hz"] / 2.0
        global_warnings.append(
            "Symbol rate was not explicit in the MAT file; fs_delay/2 was used under the official "
            "released-file Ns=2 convention and is marked estimated."
        )
    bandwidth = noise.get("bandwidth_hz") if isinstance(noise, dict) else None
    bandwidth = float(bandwidth) if _finite(bandwidth) else None
    if requested_symbol_rate:
        symbol_rate = float(requested_symbol_rate)
    elif bandwidth is not None:
        # Reserve explicit roll-off room for the reference pulse-shaping bridge.
        # The measured probe itself may occupy B at zero/special roll-off, but a
        # JSCC recommendation should not silently exceed the configured band.
        symbol_rate = float(min(measured_symbol_rate, bandwidth / 1.25))
        if symbol_rate < float(measured_symbol_rate):
            global_warnings.append(
                f"The measurement probe rate is {measured_symbol_rate:g} sym/s; the default JSCC rate "
                f"is reduced to {symbol_rate:g} sym/s so Rs*(1+0.25) fits the {bandwidth:g} Hz band."
            )
    else:
        symbol_rate = float(measured_symbol_rate)
    taps = delay.get("representative_taps", [])
    delays_ms, amplitudes, tap_warnings = _quantize_taps(taps, symbol_rate)
    recording_duration = channel.get("duration_s")
    warnings = physical_warnings(
        carrier_hz=float(channel["carrier_hz"]),
        bandwidth_hz=bandwidth,
        symbol_rate=symbol_rate,
        channel_uses=channel_uses,
        delays_ms=delays_ms,
        recording_duration_s=float(recording_duration) if _finite(recording_duration) else None,
    )

    nominal = {
        "name": "measured_nominal_acoustic_channel",
        "label": "Measured Nominal Acoustic Channel",
        "backend": "official_uwa_replay",
        "channel_file": channel["path"],
        "noise_file": analysis.get("noise", {}).get("metadata", {}).get("path"),
        "carrier_hz": channel["carrier_hz"],
        "acoustic_bandwidth_hz": bandwidth,
        "measurement_symbol_rate": measured_symbol_rate,
        "requested_jscc_symbol_rate": symbol_rate,
        "channel_uses": list(channel_uses),
        "packet_duration_s_without_overhead": _profile_packet_durations(channel_uses, symbol_rate),
        "snr_sweep_db": [float(item) for item in controlled_snr_sweep_db],
        "snr_origin": ValueOrigin.ASSUMPTION.value,
        "measured": True,
        "origin": ValueOrigin.MEASURED_CALCULATED.value,
        "delay_summary_s": delay["rms_delay_spread_s"],
        "doppler_spread_rms_hz": doppler.get("doppler_spectrum", {}).get("spread_rms_hz"),
        "replay_policy": (
            "Call official replay once on a band-limited real passband waveform. replay restores "
            "phi_hat/theta_hat/f_resamp; do not pre-apply drift or phase."
        ),
        "warnings": warnings,
        "reason": "Uses the validated measured CIR and paired measured-noise model directly.",
    }
    profiles.append(nominal)

    rms = delay["rms_delay_spread_s"]
    median_rms = float(rms["median"])
    p95_rms = float(rms["p95"])
    delay_scale = p95_rms / median_rms if median_rms > 0 else 1.0
    mismatch_delays, mismatch_amplitudes = _requantize_profile(
        [value * delay_scale for value in delays_ms],
        amplitudes,
        symbol_rate,
    )
    mismatch_quantization_warning = None
    if mismatch_delays == delays_ms and len(mismatch_delays) > 1 and delay_scale > 1.0:
        mismatch_delays[-1] += 1000.0 / symbol_rate
        mismatch_quantization_warning = (
            "The measured p95/median delay scaling collapsed to the nominal profile after integer-symbol "
            "quantization; the latest retained tap was moved by one additional symbol to create a "
            "resolvable controlled mismatch."
        )
    mismatch = {
        "name": "measured_channel_mismatch",
        "label": "Measured Channel Mismatch",
        "backend": "starter_differentiable_approximation",
        "mode": "residual_doppler" if doppler else "random_phase_multipath",
        "symbol_rate": symbol_rate,
        "carrier_hz": channel["carrier_hz"],
        "delays_ms": mismatch_delays,
        "relative_amplitudes": mismatch_amplitudes,
        "channel_uses": list(channel_uses),
        "target_rms_delay_spread_s": p95_rms,
        "doppler_spread_rms_hz": doppler.get("doppler_spectrum", {}).get("spread_rms_hz"),
        "origin": ValueOrigin.MEASURED_CALCULATED.value,
        "measured": True,
        "approximation": True,
        "reason": "Upper-tail (95th percentile) measured delay dispersion used as a controlled test mismatch.",
        "warnings": tap_warnings
        + ([mismatch_quantization_warning] if mismatch_quantization_warning else [])
        + physical_warnings(
            carrier_hz=float(channel["carrier_hz"]),
            bandwidth_hz=bandwidth,
            symbol_rate=symbol_rate,
            channel_uses=channel_uses,
            delays_ms=mismatch_delays,
            recording_duration_s=float(recording_duration) if _finite(recording_duration) else None,
        ),
    }
    profiles.append(mismatch)

    approximation = {
        "name": "measured_nominal_training_approximation",
        "label": "Measured Nominal (Differentiable Approximation)",
        "backend": "starter_differentiable",
        "mode": "random_phase_multipath",
        "symbol_rate": symbol_rate,
        "carrier_hz": channel["carrier_hz"],
        "delays_ms": delays_ms,
        "relative_amplitudes": amplitudes,
        "sound_speed_mps": 1500.0,
        "channel_uses": list(channel_uses),
        "measured": True,
        "approximation": True,
        "origin": ValueOrigin.MEASURED_CALCULATED.value,
        "warnings": tap_warnings + warnings,
        "reason": "Enables differentiable training while preserving a compact measured-PDP approximation.",
    }
    profiles.append(approximation)

    measured_band_edges = (
        [channel["carrier_hz"] - bandwidth / 2, channel["carrier_hz"] + bandwidth / 2]
        if bandwidth is not None else None
    )
    initial_delay_span = max(INITIAL_ASSUMPTIONS["multipath_delays_ms"]) / 1000.0
    max_p95 = delay["maximum_significant_delay_s"]["p95"]
    assessment = {
        "carrier_frequency": {
            "initial_hz": INITIAL_ASSUMPTIONS["carrier_hz"],
            "measured_center_hz": channel["carrier_hz"],
            "measured_band_edges_hz": measured_band_edges,
            "assessment": (
                "The initial carrier is not the measured center. Even if it lies inside the band, "
                "official replay must use params.fc rather than overriding it."
            ),
        },
        "symbol_rate": {
            "initial_symbols_per_s": INITIAL_ASSUMPTIONS["symbol_rate_symbols_per_s"],
            "measurement_probe_symbols_per_s": measured_symbol_rate,
            "assessment": (
                "A narrower JSCC waveform may fit the measured band if pulse-shaped, but it is not "
                "the probe symbol rate and changes packet duration/coherence exposure."
            ),
        },
        "delay_profile": {
            "initial_max_delay_s": initial_delay_span,
            "measured_max_significant_delay_p95_s": max_p95,
            "measured_rms_delay_median_s": median_rms,
            "assessment": "Initial taps are controlled assumptions and do not reproduce the measured PDP.",
        },
        "snr": {
            "initial_training_db": INITIAL_ASSUMPTIONS["training_snr_db"],
            "measured_snr_db": None,
            "assessment": "10 dB remains a controlled post-channel SNR; the files do not encode a link SNR.",
        },
        "channel_uses": {
            "values": list(channel_uses),
            "assessment": "Complex latent-symbol budgets, not bandwidth in Hz.",
        },
        "path_gain": {
            "assessment": (
                "h_hat preserves normalized replay gain and relative receiver power; it cannot provide "
                "absolute transmission loss or a link budget."
            )
        },
        "latency": {
            "assessment": (
                "Packet duration is channel_uses/symbol_rate before overhead. No measured end-to-end "
                "modem latency is available from CIR data."
            )
        },
    }
    return jsonable(
        {
            "schema_version": 1,
            "measured_data_available": True,
            "profiles": profiles,
            "controlled_variables": {
                "snr_sweep_db": list(controlled_snr_sweep_db),
                "training_snr_db": training_snr_db,
                "snr_note": "Controlled post-channel SNR, not measured transmit SNR.",
                "channel_uses": list(channel_uses),
            },
            "initial_assumptions": INITIAL_ASSUMPTIONS,
            "initial_assumption_assessment": assessment,
            "warnings": global_warnings,
            "limitations": [
                "No profile is optimized for PSNR without actual comparable experiment results.",
                "PDP tap reduction loses diffuse multipath and time variation.",
                "Measured replay is evaluation-only and non-differentiable.",
            ],
        }
    )

