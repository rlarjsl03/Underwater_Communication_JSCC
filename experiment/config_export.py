"""Create reproducible EXP-0..3 plans and starter-compatible configs."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from analysis.provenance import jsonable


def _profile(recommendation: dict[str, Any], name: str) -> dict[str, Any] | None:
    return next((item for item in recommendation.get("profiles", []) if item.get("name") == name), None)


def _training_config(
    *,
    experiment_name: str,
    mode: str,
    profile: dict[str, Any],
    data_root: str,
    channel_uses: int,
    seed: int,
    output: str,
    training_snr_db: float,
    epochs: int,
    batch: int,
) -> dict[str, Any]:
    return {
        "experiment_name": experiment_name,
        "data_root": data_root,
        "splits": "splits",
        "synthetic": False,
        "mode": mode,
        "snr": training_snr_db,
        "speed": 0.0,
        "k": channel_uses,
        "delays_ms": profile.get("delays_ms", [0.0]),
        "amps": profile.get("relative_amplitudes", [1.0]),
        "symbol_rate": profile.get("symbol_rate", 2000.0),
        "carrier_hz": profile.get("carrier_hz", 12000.0),
        "sound_speed": profile.get("sound_speed_mps", 1500.0),
        "channel_profile_name": profile.get("name", "unspecified"),
        "channel_parameter_origin": profile.get("origin", "assumption"),
        "epochs": epochs,
        "batch": batch,
        "lr": 0.001,
        "weight_decay": 0.0,
        "seed": seed,
        "val_channel_seed": seed * 1000,
        "deterministic": True,
        "out": output,
    }


def build_experiment_plan(
    recommendation: dict[str, Any],
    *,
    data_root: str = "data/SUIM/train_val/images",
    test_root: str = "data/SUIM/TEST/images",
    channel_uses: int = 1024,
    seeds: Sequence[int] = (42, 43, 44),
    epochs: int = 30,
    batch: int = 8,
    config_directory: str = "configs/generated",
    enabled_train_channels: Sequence[str] = ("awgn", "acoustic"),
    enabled_test_profiles: Sequence[str] | None = None,
    channel_use_sweep: Sequence[int] = (1024, 2048, 4096),
) -> dict[str, Any]:
    if channel_uses not in (1024, 2048, 4096):
        raise ValueError("the current starter supports 1024, 2048 or 4096 complex channel uses")
    channel_use_values = list(dict.fromkeys(int(item) for item in channel_use_sweep))
    if not channel_use_values or not set(channel_use_values).issubset({1024, 2048, 4096}):
        raise ValueError("channel_use_sweep supports only 1024, 2048 and 4096")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("provide at least one unique seed")
    train_choices = list(dict.fromkeys(enabled_train_channels))
    if not train_choices or not set(train_choices).issubset({"awgn", "acoustic"}):
        raise ValueError("enabled_train_channels must select awgn and/or acoustic")
    controlled = recommendation.get("controlled_variables", {})
    training_snr = float(controlled.get("training_snr_db", 10.0))
    snr_sweep = controlled.get("snr_sweep_db", [0, 5, 10, 15, 20])
    approximation = _profile(recommendation, "measured_nominal_training_approximation")
    fallback = _profile(recommendation, "synthetic_multipath_fallback")
    acoustic = approximation or fallback
    if acoustic is None:
        raise ValueError("recommendation has no starter-compatible acoustic profile")

    awgn_profile = {
        **acoustic,
        "name": "awgn_baseline_with_shared_physical_metadata",
        "origin": "mixed_metadata_and_controlled_assumption",
        "delays_ms": acoustic.get("delays_ms", [0.0]),
        "relative_amplitudes": acoustic.get("relative_amplitudes", [1.0]),
    }
    primary_seed = int(seeds[0])
    exp0 = _training_config(
        experiment_name="EXP-0 Basic AWGN validation",
        mode="awgn",
        profile=awgn_profile,
        data_root=data_root,
        channel_uses=channel_uses,
        seed=primary_seed,
        output="results/exp0_awgn",
        training_snr_db=training_snr,
        epochs=epochs,
        batch=batch,
    )
    exp1_awgn = _training_config(
        experiment_name="EXP-1 A0 AWGN-trained",
        mode="awgn",
        profile=awgn_profile,
        data_root=data_root,
        channel_uses=channel_uses,
        seed=primary_seed,
        output="results/exp1/checkpoints/A0_awgn_seed42",
        training_snr_db=training_snr,
        epochs=epochs,
        batch=batch,
    )
    exp1_acoustic = _training_config(
        experiment_name="EXP-1 A1 acoustic-trained",
        mode="random_phase_multipath",
        profile=acoustic,
        data_root=data_root,
        channel_uses=channel_uses,
        seed=primary_seed,
        output="results/exp1/checkpoints/A1_acoustic_seed42",
        training_snr_db=training_snr,
        epochs=epochs,
        batch=batch,
    )

    mismatch = _profile(recommendation, "measured_channel_mismatch") or acoustic
    nominal_eval = {
        "name": "nominal_approximation",
        "mode": "random_phase_multipath",
        "delays_ms": acoustic.get("delays_ms", [0.0]),
        "relative_amplitudes": acoustic.get("relative_amplitudes", [1.0]),
        "symbol_rate": acoustic.get("symbol_rate", 2000.0),
        "carrier_hz": acoustic.get("carrier_hz", 12000.0),
        "sound_speed_mps": acoustic.get("sound_speed_mps", 1500.0),
        "speed_mps": 0.0,
        "parameter_origin": "measured_calculated_approximation",
    }
    mismatch_eval = {
        "name": "delay_mismatch_p95",
        "mode": "random_phase_multipath",
        "delays_ms": mismatch.get("delays_ms", nominal_eval["delays_ms"]),
        "relative_amplitudes": mismatch.get("relative_amplitudes", nominal_eval["relative_amplitudes"]),
        "symbol_rate": mismatch.get("symbol_rate", nominal_eval["symbol_rate"]),
        "carrier_hz": mismatch.get("carrier_hz", nominal_eval["carrier_hz"]),
        "sound_speed_mps": mismatch.get("sound_speed_mps", 1500.0),
        "speed_mps": 0.0,
        "parameter_origin": "measured_calculated_controlled_mismatch",
    }
    doppler_spread = mismatch.get("doppler_spread_rms_hz")
    effective_speed = (
        float(doppler_spread) * float(mismatch_eval["sound_speed_mps"]) / float(mismatch_eval["carrier_hz"])
        if isinstance(doppler_spread, (int, float)) and doppler_spread > 0 else 0.0
    )
    doppler_eval = {
        **nominal_eval,
        "name": "doppler_phase_drift_heuristic",
        "mode": "residual_doppler",
        "speed_mps": effective_speed,
        "approximation_note": (
            "speed=Bd*c/fc is only an effective narrowband phase-drift mapping; it is not measured platform speed."
        ),
    }
    all_evaluation_profiles = [
        {
            **nominal_eval,
            "name": "awgn",
            "mode": "awgn",
            "parameter_origin": "controlled_assumption_with_shared_metadata",
        },
        nominal_eval,
        mismatch_eval,
        doppler_eval,
    ]
    available_test_names = {item["name"] for item in all_evaluation_profiles}
    selected_test_names = (
        list(dict.fromkeys(enabled_test_profiles))
        if enabled_test_profiles is not None else [item["name"] for item in all_evaluation_profiles]
    )
    if not selected_test_names or not set(selected_test_names).issubset(available_test_names):
        raise ValueError(f"enabled_test_profiles must be selected from {sorted(available_test_names)}")
    selected_test_profiles = [
        item for item in all_evaluation_profiles if item["name"] in selected_test_names
    ]
    evaluation_profiles = {
        "purpose": "EXP-1/2 starter evaluation from measured statistics",
        "initial_values_are_measured": bool(recommendation.get("measured_data_available")),
        "profiles_are_exact_measured_replay": False,
        "notes": [
            "These profiles are differentiable approximations for the starter.",
            "Use experiment.measured_replay and official replay for exact measured-channel evaluation.",
            "SNR remains a controlled post-channel sweep.",
        ],
        "profiles": selected_test_profiles,
    }
    exp3 = {
        "status": "interface_only_waiting_for_team_b",
        "feature_contract": {
            "input_shape": ["batch", 64, 16, 16],
            "codec": "src.feature_codec.FeatureJSCCCodec",
            "complex_channel_uses": channel_uses,
        },
        "required_external_components": ["semantic_encoder", "task_head", "task_metric_definition"],
        "mIoU_result": None,
        "policy": "Do not generate semantic performance until team-B components and labels are supplied.",
    }
    config_root = config_directory.replace("\\", "/").rstrip("/")
    selected_train_runs = []
    checkpoint_arguments = []
    commands = {"exp0": f"python train.py --config {config_root}/exp0.yaml"}
    if "awgn" in train_choices:
        selected_train_runs.append(exp1_awgn)
        checkpoint_arguments.append("--checkpoint A0=results/exp1/checkpoints/A0_awgn_seed42/best.pt")
        commands["exp1_a0"] = f"python train.py --config {config_root}/exp1_a0_awgn.yaml"
    if "acoustic" in train_choices:
        selected_train_runs.append(exp1_acoustic)
        checkpoint_arguments.append("--checkpoint A1=results/exp1/checkpoints/A1_acoustic_seed42/best.pt")
        commands["exp1_a1"] = f"python train.py --config {config_root}/exp1_a1_acoustic.yaml"
    checkpoint_text = " ".join(checkpoint_arguments)
    commands["exp1_evaluate"] = (
        f"python evaluate.py {checkpoint_text} --profiles {config_root}/exp2_profiles.yaml --snrs "
        + ",".join(str(item) for item in snr_sweep)
        + " --plot-kind exp1 --out-dir results/exp1/evaluation"
    )
    commands["exp2_evaluate"] = (
        f"python evaluate.py {checkpoint_text} --profiles {config_root}/exp2_profiles.yaml --snrs "
        + ",".join(str(item) for item in snr_sweep)
        + " --plot-kind exp2 --out-dir results/exp2"
    )
    return jsonable(
        {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "data": {
                "train_val_images": data_root,
                "official_test_images": test_root,
                "split_policy": "fixed manifest; SubPipe uses chunk/mission groups; SUIM TEST never trains",
            },
            "reproducibility": {
                "seeds": list(seeds),
                "deterministic": True,
                "same_test_images_and_channel_realizations": True,
                "minimum_independent_training_seeds_for_report": 3,
            },
            "automatic_sweeps": {
                "snr_db": list(snr_sweep),
                "channel_uses": channel_use_values,
                "test_profiles": selected_test_names,
                "training_seeds": list(seeds),
                "policy": (
                    "SNR/profile sweeps share each checkpoint; channel-use values require separate models "
                    "and are exported as independent training YAML files."
                ),
            },
            "exp0": {"status": "ready", "train": exp0},
            "exp1": {
                "status": "ready" if len(selected_train_runs) == 2 else "partial_selection",
                "enabled_train_channels": train_choices,
                "train_runs": selected_train_runs,
                "test_profiles": evaluation_profiles,
                "metrics": ["PSNR", "SSIM"],
            },
            "exp2": {
                "status": "ready",
                "train_channels": train_choices,
                "enabled_test_profiles": selected_test_names,
                "test_profiles": evaluation_profiles,
                "metrics": ["PSNR_drop_dB", "SSIM_drop", "standard_deviation", "confidence_interval"],
            },
            "exp3": exp3,
            "commands": commands,
        }
    )


def write_yaml(path: str | Path, payload: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(jsonable(payload), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return destination


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def export_plan_bundle(
    output_directory: str | Path,
    plan: dict[str, Any],
) -> list[Path]:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    written = [write_yaml(output / "experiment_plan.yaml", plan)]
    written.append(write_yaml(output / "exp0.yaml", plan["exp0"]["train"]))
    for run in plan["exp1"]["train_runs"]:
        if run["mode"] == "awgn":
            written.append(write_yaml(output / "exp1_a0_awgn.yaml", run))
        else:
            written.append(write_yaml(output / "exp1_a1_acoustic.yaml", run))
    written.append(write_yaml(output / "exp1.yaml", plan["exp1"]))
    written.append(write_yaml(output / "exp2.yaml", plan["exp2"]))
    written.append(write_yaml(output / "exp2_profiles.yaml", plan["exp2"]["test_profiles"]))
    written.append(write_json(output / "exp2_profiles.json", plan["exp2"]["test_profiles"]))
    written.append(write_yaml(output / "exp3_interface.yaml", plan["exp3"]))
    sweep_directory = output / "sweeps"
    sweep_runs = [("exp0", plan["exp0"]["train"])]
    for run in plan["exp1"]["train_runs"]:
        label = "exp1_a0" if run["mode"] == "awgn" else "exp1_a1"
        sweep_runs.append((label, run))
    for label, base_config in sweep_runs:
        for channel_uses in plan["automatic_sweeps"]["channel_uses"]:
            config = deepcopy(base_config)
            config["k"] = int(channel_uses)
            config["experiment_name"] = f"{base_config['experiment_name']} / k={channel_uses}"
            config["out"] = f"results/channel_use_sweep/{label}_k{channel_uses}_seed{config['seed']}"
            written.append(
                write_yaml(sweep_directory / f"{label}_k{channel_uses}.yaml", config)
            )
    return written

