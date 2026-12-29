"""Reproduce original-image metrics, then evaluate EXP-4 on the frozen SubPipe split."""

import argparse
from dataclasses import dataclass
import json
from math import isclose
from pathlib import Path
from statistics import mean

import _bootstrap  # noqa: F401
import matplotlib
from torch import nn

from analysis.synthetic_turbidity import BACKSCATTER_RGB, LEVELS, TurbidityDataset
from analysis.turbidity_results import (LOW_BASELINE_IOU, MODEL_NAMES, plot_score_tables,
                                       plot_visual_examples, read_csv, write_score_tables)
from data_adapters.subpipe_segmentation import write_csv
from experiment.task_runs import (dataset, dataset_identity, digest, load_clean, loader, read_yaml,
                                  resolve_profile, run_directory, runtime, score, write_yaml)
from scripts.evaluate import paired_checkpoints
from src.channels.surrogate import PairedChannel, sample_seed
from src.models.task import build_jscc


DEFAULT_OUTPUT = Path("results/turbidity_stress")
SEEDS = (42, 43, 44)
K = 1024
TEST_SNR_DB = 10.0
NOISE_SEED = 29437
TEST_IMAGES = 24
L0_TOLERANCE = 1e-7
COUNT_FIELDS = ("images", "valid_pixels", "pipeline_gt_pixels", "pipeline_union_pixels", "pipeline_pred_pixels")
CONFUSION_FIELDS = ("true_background", "false_pipeline", "missed_pipeline", "intersection_pipeline")
PUBLISHED_CHANNELS = {"untransmitted_rgb": "No channel", "awgn": "AWGN",
                      "matched": "Black nominal holdout", "mismatch": "Black late holdout"}


@dataclass
class Evaluation:
    metadata: dict
    model: nn.Module
    task: nn.Module | None
    channel: PairedChannel | None
    reference_path: Path
    reference: dict
    reference_frames: list[dict]


def verified_checkpoint(path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError(f"Checkpoint SHA-256 differs from archived evaluation: {path}")
    return expected_sha


def open_archive(stage, seed, canonical, identity, sample_ids):
    archive = Path(f"results/{stage}/seed{seed}/evaluation")
    config = read_yaml(archive / "config_resolved.yaml")
    summary = json.loads((archive / "evaluation_summary.json").read_text(encoding="utf-8"))
    common = ("dataset", "task_architecture", "batch_size", "workers", "cpu_threads", "foreground_weight")
    if (any(config.get(key) != canonical.get(key) for key in common)
            or config["seed"] != seed or config["k"] != K or float(config["train_snr_db"]) != TEST_SNR_DB
            or float(TEST_SNR_DB) not in config["test_snr_db"] or config["device_used"] != "cpu"
            or config["evaluation_noise_seed"] != NOISE_SEED or summary["paired_noise_seed"] != NOISE_SEED
            or config["test_identity"] != identity or summary["identity"] != identity
            or summary["test_sample_ids"] != sample_ids):
        raise ValueError(f"Archived run differs from the fixed EXP-4 evaluation protocol: {archive}")
    return archive, config, summary


def archived_case(archive, kind, seed, **condition):
    expected = {"model": kind, "train_seed": str(seed), **condition}
    metrics_path = archive / "metrics.csv"
    matches = [row for row in read_csv(metrics_path) if all(row[key] == value for key, value in expected.items())]
    frames = [row for row in read_csv(archive / "per_frame.csv")
              if all(row[key] == value for key, value in expected.items())]
    if len(matches) != 1 or len(frames) != TEST_IMAGES:
        raise ValueError(f"Missing unambiguous per-seed L0 reference in {metrics_path} for {expected}")
    return metrics_path, matches[0], frames


def prepare_evaluations(canonical, identity, sample_ids, device, include_late):
    evaluations, channels = [], {}
    for seed in SEEDS:
        stages = (open_archive(stage, seed, canonical, identity, sample_ids) for stage in ("stage5", "stage6"))
        stage5, stage6 = stages
        clean_path = stage5[1]["clean_checkpoint"]
        if clean_path != stage6[1]["clean_checkpoint"]:
            raise ValueError(f"AWGN and Black use different fixed segmentation checkpoints for seed {seed}")
        clean_summary = json.loads(Path(clean_path).with_name("training_summary.json").read_text(encoding="utf-8"))
        clean_sha = verified_checkpoint(clean_path, clean_summary["checkpoint_sha256"])
        architecture = canonical["task_architecture"]
        clean = load_clean(clean_path, identity, device, architecture).eval().requires_grad_(False)
        evaluations.append(Evaluation(
            {"experiment": "EXP-4A", "evaluation_channel": "untransmitted_rgb", "channel_scope": "NO_TRANSMISSION",
             "channel_provenance": "NOT_APPLICABLE", "channel_mismatch": "NOT_APPLICABLE", "model": "clean",
             "training": "clean", "train_seed": seed, "channel_uses": 0, "test_snr_db": None, "noise_seed": None,
             "checkpoint": clean_path, "checkpoint_sha256": clean_sha},
            clean, None, None, *archived_case(Path("results/stage4/evaluation"), "clean", seed)))
        cases = ((stage5, "awgn", [("EXP-4A", "awgn")]),
                 (stage6, "black_surrogate", [("EXP-4B", "matched")] + ([("EXP-4C", "mismatch")] if include_late else [])))
        for (archive, config, summary), training, conditions in cases:
            settings = {"checkpoints": [entry for entry in config["evaluation"]["checkpoints"]
                                        if entry["training"] == training]}
            for entry in settings["checkpoints"]:
                verified_checkpoint(entry["path"], summary["checkpoints"][entry["path"]])
            pair = paired_checkpoints(settings, config, identity)[training, seed]
            train_profile = resolve_profile(config["train_channel"])
            models = {}
            for kind, (entry, checkpoint) in pair.items():
                if checkpoint["channel"] != train_profile:
                    raise ValueError(f"Checkpoint training channel differs from archived configuration: {entry['path']}")
                model = build_jscc(kind, K, None, architecture).to(device)
                model.load_state_dict(checkpoint["model"])
                models[kind] = model.eval().requires_grad_(False)
            for experiment, condition in conditions:
                profile = resolve_profile(config["evaluation"]["conditions"][condition])
                if profile != config["resolved_channels"][condition]:
                    raise ValueError(f"Channel profile differs from archived evaluation: {archive}/{condition}")
                if profile["kind"] == "measured_surrogate":
                    train_interval, test_interval = train_profile["interval_s"], profile["interval_s"]
                    if (profile["recording_sha256"] != train_profile["recording_sha256"]
                            or min(train_interval[1], test_interval[1]) > max(train_interval[0], test_interval[0])):
                        raise ValueError(f"Black recording lineage or holdout interval invalid: {condition}")
                if condition not in channels:
                    channels[condition] = PairedChannel(profile).to(device)
                if profile != channels[condition].profile:
                    raise ValueError(f"Channel profile differs between training seeds: {condition}")
                for kind, (entry, _) in pair.items():
                    path, reference, frames = archived_case(archive, kind, seed, training=training,
                                                           evaluation_channel=condition, test_snr_db=str(TEST_SNR_DB))
                    if (entry["path"] != reference["checkpoint"] or int(reference["k"]) != K
                            or int(reference["noise_seed"]) != NOISE_SEED):
                        raise ValueError(f"Evaluation CSV provenance differs from archived run: {path}")
                    evaluations.append(Evaluation(
                        {"experiment": experiment, "evaluation_channel": condition, "channel_scope": profile["channel_scope"],
                         "channel_provenance": profile["provenance"], "channel_mismatch": "YES" if condition == "mismatch" else "NO",
                         "model": kind, "training": training, "train_seed": seed, "channel_uses": K,
                         "test_snr_db": TEST_SNR_DB, "noise_seed": NOISE_SEED, "checkpoint": entry["path"],
                         "checkpoint_sha256": summary["checkpoints"][entry["path"]]},
                        models[kind], clean if kind == "image" else None, channels[condition], path, reference, frames))
    return sorted(evaluations, key=lambda case: (case.metadata["experiment"], case.metadata["train_seed"], case.metadata["model"]))


def l0_verification(case, metrics, frames):
    iou_error = metrics["pipeline_iou"] - float(case.reference["pipeline_iou"])
    miou_error = metrics["miou"] - float(case.reference["miou"])
    frame_changes = sum(any(frame[key] != int(reference[key]) for key in CONFUSION_FIELDS)
                        for frame, reference in zip(frames, case.reference_frames, strict=True))
    counts_match = all(metrics[key] == int(case.reference[key]) for key in COUNT_FIELDS)
    return {**case.metadata, "reference_csv": case.reference_path.as_posix(),
            "reference_pipeline_iou": case.reference["pipeline_iou"], "pipeline_iou": metrics["pipeline_iou"],
            "pipeline_iou_error": iou_error, "reference_miou": case.reference["miou"], "miou": metrics["miou"],
            "miou_error": miou_error, "frames_with_confusion_changes": frame_changes, "counts_match": counts_match,
            "l0_pass": abs(iou_error) <= L0_TOLERANCE and abs(miou_error) <= L0_TOLERANCE and counts_match and not frame_changes}


def check_final_table(l0_rows):
    published = read_csv(Path("FINAL_RESULTS_TABLE.csv"))
    train_channels = {"clean": "No channel", "awgn": "AWGN", "black_surrogate": "Black CIR surrogate"}
    for experiment, kind in sorted({(r["experiment"], r["model"]) for r in l0_rows}):
        group = [r for r in l0_rows if r["experiment"] == experiment and r["model"] == kind]
        case = group[0]
        expected = [r for r in published if r["model"] == MODEL_NAMES[kind]
                    and r["channel_uses"] == str(case["channel_uses"])
                    and (float(r["test_snr_db"]) if r["test_snr_db"] else None) == case["test_snr_db"]
                    and r["train_channel"] == train_channels[case["training"]]
                    and r["test_channel"] == PUBLISHED_CHANNELS[case["evaluation_channel"]]
                    and r["seeds"] == ";".join(map(str, SEEDS)) and int(r["test_frames"]) == TEST_IMAGES]
        if (len(expected) != 1 or any(not isclose(mean(r[metric] for r in group), float(expected[0][f"{metric}_mean"]),
                                                 rel_tol=0, abs_tol=L0_TOLERANCE) for metric in ("pipeline_iou", "miou"))):
            raise ValueError(f"Reproduced L0 differs from FINAL_RESULTS_TABLE.csv: {experiment}/{kind}")


def channel_draws(case, sample_ids):
    if case.channel is None:
        return {}
    noise = [sample_seed(NOISE_SEED, name, "noise") for name in sample_ids]
    starts = [None] * len(sample_ids)
    if case.channel.bank is not None:
        path_seeds = [sample_seed(NOISE_SEED, name, "propagation") for name in sample_ids]
        starts = case.channel.bank.packet_start_indices(K, path_seeds)
    return {name: {"standardized_noise_seed": seed, "cir_start_snapshot": start}
            for name, seed, start in zip(sample_ids, noise, starts, strict=True)}


def run(out, include_late):
    matplotlib.use("Agg")
    canonical = read_yaml(Path("results/stage5/seed42/evaluation/config_resolved.yaml"))
    dataset_settings = {**canonical["dataset"], "augment": False}
    device = runtime({**canonical, "device": "cpu"})
    with run_directory(out, device) as output:
        identity = dataset_identity(dataset_settings)
        test_data = dataset(dataset_settings, "test")
        sample_ids = [row["sample_id"] for row in test_data.rows]
        if len(sample_ids) != TEST_IMAGES or len(set(sample_ids)) != TEST_IMAGES:
            raise ValueError("EXP-4 requires the original 24 unique SubPipe test frames")
        cases = prepare_evaluations(canonical, identity, sample_ids, device, include_late)
        for case in cases:
            if [r["sample_id"] for r in case.reference_frames] != sample_ids:
                raise ValueError(f"Ordered test IDs differ from archived per-frame results: {case.reference_path}")
        example_indices = (0, len(test_data) // 2, len(test_data) - 1)
        write_yaml(output / "turbidity_config.yaml", {
            "experiment": "EXP-4: Synthetic Turbidity Robustness of Task-Oriented Semantic JSCC",
            "dataset": dataset_settings, "test_identity": identity, "ordered_test_sample_ids": sample_ids,
            "ordered_visual_sample_ids": [sample_ids[i] for i in example_indices], "test_images": TEST_IMAGES,
            "input_size_px": [128, 128], "test_data_provenance": "MEASURED", "degradation_provenance": "SYNTHETIC",
            "transform": "t * I_original + (1 - t) * A, clipped to [0, 1] with exact identity at L0",
            "backscatter_rgb": list(BACKSCATTER_RGB),
            "levels": {level: {"transmittance": t, "name": name} for level, (t, name) in LEVELS.items()},
            "training_seeds": list(SEEDS), "channel_uses": K, "test_snr_db": TEST_SNR_DB,
            "evaluation_noise_seed": NOISE_SEED, "device": str(device), "batch_size": canonical["batch_size"],
            "snr_definition": "Finite-frame mean complex signal-to-noise power at the receiver after propagation",
            "propagation_and_noise_pairing": "PairedChannel streams keyed by seed and sample ID, fixed across levels",
            "aggregation": "Global pixel confusion per training seed. Mean and sample SD across training seeds.",
            "reconstruction_metric_reference": "Input RGB of the corresponding level after the synthetic transform",
            "l0_absolute_tolerance": L0_TOLERANCE, "near_zero_baseline_iou_flag_below": LOW_BASELINE_IOU,
            "include_black_late": include_late,
            "channels": {c.metadata["evaluation_channel"]: c.channel.profile for c in cases if c.channel is not None},
            "frozen_evaluations": [c.metadata for c in cases],
        })
        rows, all_frames = [], []
        for level, (transmittance, name) in LEVELS.items():
            batches = loader(TurbidityDataset(test_data, level), canonical, "test")
            l0 = []
            for case in cases:
                meta = case.metadata
                metrics, frames, _ = score(meta["model"], case.model, case.task, batches, device, canonical,
                                            channel=case.channel, snr=meta["test_snr_db"], noise_seed=NOISE_SEED,
                                            per_frame=True)
                if ([f["sample_id"] for f in frames] != sample_ids
                        or any(f[key] != int(r[key]) for f, r in zip(frames, case.reference_frames, strict=True)
                               for key in ("valid_pixels", "pipeline_gt_pixels"))):
                    raise ValueError("Test exposure or ground-truth pixel counts changed")
                if case.channel is not None and not isclose(metrics["mean_tx_power"], 1.0, rel_tol=0, abs_tol=2e-6):
                    raise ValueError(f"Complex symbol normalization invalid at {level}: {meta}")
                level_meta = {**meta, "level": level, "level_name": name, "transmittance": transmittance}
                rows.append({**level_meta, **metrics})
                draws = channel_draws(case, sample_ids)
                all_frames.extend({**level_meta, **frame, **draws.get(frame["sample_id"], {})} for frame in frames)
                if level == "L0":
                    l0.append(l0_verification(case, metrics, frames))
            if level == "L0":
                write_csv(output / "l0_reproduction.csv", l0)
                if not all(row["l0_pass"] for row in l0):
                    raise ValueError(f"L0 differs from archived per-seed results. See {output / 'l0_reproduction.csv'}")
                check_final_table(l0)
                print(f"L0 gate passed: {len(l0)} seed/condition checks, original 24 masks and final table", flush=True)
            print(f"{level}: evaluated {len(cases)} seed/condition pairs on {TEST_IMAGES} frames", flush=True)
        write_score_tables(output, rows, all_frames)
        plot_score_tables(output)
        plot_visual_examples(output, test_data, example_indices)
        print(f"Saved {len(rows)} metrics rows and {len(all_frames)} per-frame rows to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-late", action="store_true", help="Also evaluate the Black late holdout (EXP-4C)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Fresh output directory inside results/turbidity_stress")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(DEFAULT_OUTPUT.resolve()):
        parser.error("--out must stay inside results/turbidity_stress")
    run(args.out, args.include_late)


if __name__ == "__main__":
    main()
