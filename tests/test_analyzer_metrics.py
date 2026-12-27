import numpy as np

from analysis.cir_metrics import NoiseFloorPolicy, calculate_delay_metrics
from analysis.doppler import doppler_spectrum, temporal_correlation
from analysis.synthetic_validation import run_synthetic_validation


def test_known_three_tap_rms_delay_and_maximum_delay():
    fs_delay = 1000.0
    h = np.zeros((16, 2, 20), dtype=np.complex128)
    delays = np.array([0, 4, 12])
    amplitudes = np.array([1.0, 0.55, 0.30])
    h[:, :, delays] = amplitudes
    result = calculate_delay_metrics(
        h,
        fs_delay,
        NoiseFloorPolicy(noise_margin_db=0, peak_relative_limit_db=-40),
    )
    power = amplitudes**2
    seconds = delays / fs_delay
    mean = np.sum(power * seconds) / power.sum()
    expected = np.sqrt(np.sum(power * (seconds - mean) ** 2) / power.sum())
    assert np.allclose(result.rms_delay_spread_s, expected)
    assert np.allclose(result.maximum_significant_delay_s, 0.012)


def test_doppler_spectrum_finds_complex_tone_and_correlation_does_not_false_decorrelate():
    fs = 100.0
    frequency = 3.0
    time = np.arange(2048) / fs
    series = np.exp(2j * np.pi * frequency * time)
    result = doppler_spectrum(series, fs)
    assert abs(result["centroid_hz"] - frequency) <= 2 * result["frequency_resolution_hz"]
    correlation = temporal_correlation(series, fs, maximum_lag_seconds=5)
    assert correlation["coherence_time_s"] is None
    assert correlation["censored"] is True


def test_complete_synthetic_calculation_validation_passes():
    result = run_synthetic_validation()
    assert result["synthetic"] is True
    assert result["paper_result_eligible"] is False
    assert result["all_passed"] is True

