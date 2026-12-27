"""Analytic checks for the Stage 3 diagnostics and window-specific guard rules."""

import json
from pathlib import Path

import numpy as np
import pytest

from analysis.channel_validation import empirical_frequency_coherence, surrogate_rms_delays
from analysis.doppler import doppler_spectrum
from experiment.task_runs import digest, write_yaml
from recommend.parameter_profiles import _packet_candidates


def test_empirical_frequency_coherence_matches_direct_bin_products():
    rng = np.random.default_rng(42)
    band = rng.normal(size=(8, 24)) + 1j * rng.normal(size=(8, 24))
    result = empirical_frequency_coherence(band, 12000 + 25 * np.arange(24))
    for lag, rho in enumerate(result["correlation_magnitude"]):
        a, b = band[:, :band.shape[1] - lag], band[:, lag:]
        expected = abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
        assert rho == pytest.approx(expected)
    assert result["frequency_bin_resolution_hz"] == 25
    assert result["maximum_usable_lag_hz"] == 300
    flat = empirical_frequency_coherence(np.ones_like(band), np.arange(24))
    assert flat["bc_at_0.5_hz"] is None
    assert empirical_frequency_coherence(np.zeros_like(band), np.arange(24)) is None


def test_equal_welch_resolution_and_packet_delay_rms():
    rate = 125.
    tone = np.exp(2j * np.pi * 6 * np.arange(700) / rate)
    for span in (550, 700):
        data = doppler_spectrum(tone[:span], rate, segment_samples=250)
        assert data["frequency_resolution_hz"] == .5
        assert data["welch_segment_samples"] == 250
        assert data["centroid_hz"] == pytest.approx(6., abs=.03)
    taps = np.array([[1., 1.], [1., 0.], [0., 0.]], dtype=complex)
    spreads = surrogate_rms_delays(taps, [0, 4], 1000.)
    assert spreads[0] == pytest.approx(.002)
    assert spreads[1] == 0.
    assert np.isnan(spreads[2])


def test_heldout_window_checks_preserve_train_selected_guard():
    data = {"channel": {"bandwidth_hz": 12500., "carrier_hz": 18000., "duration_s": 30.},
            "symbol_rate_sps": 2000., "windows": {}, "surrogate_banks": {}}
    for index, (name, lag) in enumerate((("train", 2), ("val", 3), ("matched", 3), ("test", 1))):
        data["windows"][name] = {
            "interval_s": [7 * index, 7 * index + 5.],
            "delay": {"maximum_significant_excess_delay_s": {"p95": .00076}},
            "time": {"coherence_time_s": .08},
        }
        data["surrogate_banks"][name] = {"delays_symbols": [0, lag]}
    checks, guard = _packet_candidates(data)
    assert guard["train_selected_guard_symbols"] == 2
    assert guard["post_audit_envelope_guard_symbols"] == 3
    assert checks["train"]["train_selected_guard"][1024]["candidate_fits"]
    matched = checks["matched"]["train_selected_guard"][1024]
    assert matched["minimum_delay_guard_symbols"] == 3
    assert not matched["guard_fits"]
    assert checks["matched"]["post_audit_envelope_guard"][1024]["candidate_fits"]
    data["windows"]["test"]["interval_s"] = [17., 25.]
    with pytest.raises(ValueError, match="ordered, disjoint"):
        _packet_candidates(data)


def test_stage6_rejects_overlap_between_validation_and_nominal_holdout(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_stage6 import verified_windows

    # Synthetic diagnostic bank, shared here to exercise the split metadata checks.
    bank = tmp_path / "synthetic_bank.npz"
    np.savez(bank, taps=np.ones((100, 1), dtype=np.complex64), delays=[0], fs_time=125., symbol_rate=2000.)
    config_path = tmp_path / "synthetic_profiles.yaml"
    audit_path = tmp_path / "synthetic_audit.json"
    profiles, windows, banks = {}, {}, {}
    for index, name in enumerate(("train", "val", "matched", "test")):
        start, end = 225 * index, 225 * index + 100
        windows[name] = {"indices": [start, end], "interval_s": [start / 125., end / 125.]}
        banks[name] = {"path": bank.name, "sha256": digest(bank), "delays_symbols": [0]}
        profiles[name] = {"kind": "measured_surrogate", "provenance": "DERIVED", "window": name,
                          "interval_s": windows[name]["interval_s"], "recording_sha256": "synthetic",
                          "bank_path": str(bank), "bank_sha256": digest(bank), "symbol_rate_sps": 2000.,
                          "delays_symbols": [0]}
    audit = {"status": "MEASURED", "symbol_rate_sps": 2000., "guard_s_between_windows": 1.,
             "channel": {"codename": "black", "path": str(tmp_path / "synthetic.mat"), "fs_time_hz": 125.,
                         "channel_file_sha256": "synthetic", "selected_receiver": 0, "snapshot_count": 775},
             "windows": windows, "surrogate_banks": banks}
    write_yaml(config_path, {"profiles": profiles})
    template = {"train_channel": {"file": str(config_path), "key": "train"},
                "val_channel": {"file": str(config_path), "key": "val"},
                "evaluation": {"conditions": {"matched": {"file": str(config_path), "key": "matched"},
                                             "mismatch": {"file": str(config_path), "key": "test"}}}}
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    assert verified_windows(template, audit_path, 1024)["windows"]["matched"]["gap_before_s"] == 1.
    windows["matched"] = {"indices": [300, 400], "interval_s": [2.4, 3.2]}
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="matched overlaps"):
        verified_windows(template, audit_path, 1024)
