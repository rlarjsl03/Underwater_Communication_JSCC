import yaml

from experiment.config_export import build_experiment_plan, export_plan_bundle
from recommend.parameter_rules import build_recommendation


def _measured_analysis():
    return {
        "actual_measured_channel_analyzed": True,
        "channel": {
            "path": "black.mat",
            "carrier_hz": 18000.0,
            "fs_delay_hz": 25000.0,
            "duration_s": 37.0,
        },
        "noise": {"metadata": {"path": "black_noise.mat", "bandwidth_hz": 12500.0}},
        "derived_metadata": {"symbol_rate_symbols_per_s": 12500.0},
        "delay": {
            "rms_delay_spread_s": {"median": 0.0005, "p05": 0.0003, "p95": 0.001},
            "maximum_significant_delay_s": {"p95": 0.004},
            "representative_taps": [
                {"relative_delay_s": 0.0, "relative_amplitude": 1.0},
                {"relative_delay_s": 0.001, "relative_amplitude": 0.4},
            ],
        },
        "doppler": {"doppler_spectrum": {"spread_rms_hz": 1.5}},
    }


def test_no_measured_data_never_creates_measured_profile():
    result = build_recommendation(None)
    assert result["measured_data_available"] is False
    assert all(not profile.get("measured") for profile in result["profiles"])
    assert {profile["label"] for profile in result["profiles"]} == {
        "AWGN Baseline",
        "Synthetic Multipath Fallback",
    }


def test_measured_profiles_and_exp3_truthfulness(tmp_path):
    recommendation = build_recommendation(_measured_analysis())
    names = {profile["name"] for profile in recommendation["profiles"]}
    assert "measured_nominal_acoustic_channel" in names
    assert "measured_channel_mismatch" in names
    mismatch = next(
        profile for profile in recommendation["profiles"]
        if profile["name"] == "measured_channel_mismatch"
    )
    nominal = next(
        profile for profile in recommendation["profiles"]
        if profile["name"] == "measured_nominal_training_approximation"
    )
    assert mismatch["delays_ms"] != nominal["delays_ms"]
    assert all(
        abs(delay_ms * mismatch["symbol_rate"] / 1000 - round(delay_ms * mismatch["symbol_rate"] / 1000)) < 1e-9
        for delay_ms in mismatch["delays_ms"]
    )
    plan = build_experiment_plan(recommendation)
    assert plan["exp3"]["mIoU_result"] is None
    assert plan["exp3"]["status"] == "interface_only_waiting_for_team_b"
    paths = export_plan_bundle(tmp_path, plan)
    assert paths
    loaded = yaml.safe_load((tmp_path / "exp2.yaml").read_text(encoding="utf-8"))
    assert loaded["status"] == "ready"
    train = yaml.safe_load((tmp_path / "exp1_a1_acoustic.yaml").read_text(encoding="utf-8"))
    assert "channel_parameter_origin" in train
    assert (tmp_path / "sweeps" / "exp1_a1_k4096.yaml").is_file()


def test_planner_can_select_train_and_test_channels(tmp_path):
    recommendation = build_recommendation(_measured_analysis())
    plan = build_experiment_plan(
        recommendation,
        enabled_train_channels=["awgn"],
        enabled_test_profiles=["awgn", "delay_mismatch_p95"],
    )
    assert plan["exp1"]["status"] == "partial_selection"
    assert [run["mode"] for run in plan["exp1"]["train_runs"]] == ["awgn"]
    assert plan["exp2"]["enabled_test_profiles"] == ["awgn", "delay_mismatch_p95"]
    paths = export_plan_bundle(tmp_path, plan)
    assert tmp_path / "exp1_a0_awgn.yaml" in paths
    assert not (tmp_path / "exp1_a1_acoustic.yaml").exists()

