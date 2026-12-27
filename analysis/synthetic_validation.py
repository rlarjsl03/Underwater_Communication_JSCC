"""Analytic synthetic checks for delay and Doppler calculations only."""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.cir_metrics import NoiseFloorPolicy, analyze_delay_domain
from analysis.doppler import analyze_doppler_domain
from analysis.provenance import jsonable


def run_synthetic_validation(seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    fs_delay = 2000.0
    fs_time = 100.0
    snapshots = 2048
    receivers = 2
    delay_taps = 40
    delays = np.array([0, 8, 24])
    amplitudes = np.array([1.0, 0.55, 0.30])
    doppler_hz = 3.0
    time = np.arange(snapshots) / fs_time
    h = (
        rng.normal(scale=1e-4, size=(snapshots, receivers, delay_taps))
        + 1j * rng.normal(scale=1e-4, size=(snapshots, receivers, delay_taps))
    )
    receiver_phase = np.array([0.0, 0.4])
    for receiver in range(receivers):
        rotation = np.exp(1j * (2 * np.pi * doppler_hz * time + receiver_phase[receiver]))
        for delay, amplitude in zip(delays, amplitudes):
            h[:, receiver, delay] += amplitude * rotation

    power = amplitudes**2
    delay_seconds = delays / fs_delay
    expected_mean = float(np.sum(power * delay_seconds) / power.sum())
    expected_rms = float(
        np.sqrt(np.sum(power * (delay_seconds - expected_mean) ** 2) / power.sum())
    )
    delay_result, _ = analyze_delay_domain(
        h,
        fs_delay,
        fs_time,
        NoiseFloorPolicy(noise_margin_db=10, peak_relative_limit_db=-35),
    )
    doppler_result = analyze_doppler_domain(h, fs_time, carrier_hz=12000.0)
    measured_rms = float(delay_result["rms_delay_spread_s"]["median"])
    measured_centroid = float(doppler_result["doppler_spectrum"]["centroid_hz"])
    delay_error = abs(measured_rms - expected_rms)
    doppler_error = abs(measured_centroid - doppler_hz)
    resolution = float(doppler_result["doppler_spectrum"]["frequency_resolution_hz"])
    checks = {
        "rms_delay": {
            "expected_s": expected_rms,
            "calculated_s": measured_rms,
            "absolute_error_s": delay_error,
            "tolerance_s": 1.0 / fs_delay / 20.0,
            "passed": delay_error <= 1.0 / fs_delay / 20.0,
        },
        "doppler_centroid": {
            "expected_hz": doppler_hz,
            "calculated_hz": measured_centroid,
            "absolute_error_hz": doppler_error,
            "tolerance_hz": 2.0 * resolution,
            "passed": doppler_error <= 2.0 * resolution,
        },
    }
    return jsonable(
        {
            "synthetic": True,
            "paper_result_eligible": False,
            "purpose": "calculation correctness only",
            "checks": checks,
            "all_passed": all(item["passed"] for item in checks.values()),
        }
    )

