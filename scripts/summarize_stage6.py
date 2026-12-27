"""Audit the Black surrogate evaluations and generate the paired results and Figure 4."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from analysis.task_results import mismatch_figure, read_observations
from data_adapters.subpipe_segmentation import json_file, write_csv
from experiment.task_runs import digest, read_yaml, run_directory
from src.channels.surrogate import CIRBank, sample_seed
from summarize_stage5 import read_csv, read_json, statistics


TRAINING = ("awgn", "black_surrogate")
MODELS = ("image", "semantic")
EVALUATION = ("awgn", "matched", "mismatch")
METRICS = ("pipeline_iou", "miou", "psnr_db", "ssim")


def condition(row):
    return row["training"], row["model"], row["evaluation_channel"], float(row["test_snr_db"])


def verified_checkpoints(run, rows, metadata, config, audit, prior):
    entries = config["evaluation"]["checkpoints"]
    paths = {(entry["training"], entry["model"]): entry["path"] for entry in entries}
    saved = metadata["checkpoints"]
    if (paths.keys() != set(product(TRAINING, MODELS)) or len(entries) != len(paths)
            or saved != {path: digest(path) for path in paths.values()}
            or {paths["awgn", model]: saved[paths["awgn", model]] for model in MODELS} != prior["checkpoints"]):
        raise ValueError(f"The evaluation checkpoints differ from the Stage 5 or Stage 6 weights: {run}")

    checks = {}
    for model in MODELS:
        folder = run / model
        settings = read_yaml(folder / "config_resolved.yaml")
        info = read_json(folder / "training_summary.json")
        history = read_csv(folder / "history.csv")
        if model == "image":
            best = min(history, key=lambda row: float(row["val_loss"]))
        else:
            best = max(history, key=lambda row: (float(row["val_pipeline_iou"] or -1), -float(row["val_loss"])))
        best_epoch = int(best["epoch"])
        path = paths["black_surrogate", model]
        if (Path(path).resolve() != (folder / "best.pt").resolve() or saved[path] != info["checkpoint_sha256"]
                or read_json(folder / "run.json")["exit_code"] != 0 or info["best_epoch"] != best_epoch
                or settings["resolved_run"]["channel"] != audit["windows"]["train"]["profile"]
                or settings["validation_channel"] != audit["windows"]["val"]["profile"]
                or any(int(row["best_epoch"]) != best_epoch for row in rows
                       if (row["training"], row["model"]) == ("black_surrogate", model))):
            raise ValueError(f"Black-surrogate validation selection differs for {folder}")
        checks[model] = {"epoch": best_epoch, "validation_loss": float(best["val_loss"]),
                         "validation_pipeline_iou": float(best["val_pipeline_iou"]), "checkpoint_sha256": saved[path]}
    return checks


def checked_seed(root, stage5, reference, audit, seed):
    run = root / f"seed{seed}"
    evaluation = run / "evaluation"
    prior = stage5 / f"seed{seed}"
    config = read_yaml(evaluation / "config_resolved.yaml")
    metadata = read_json(evaluation / "evaluation_summary.json")
    previous = read_json(prior / "evaluation/evaluation_summary.json")
    ids = reference["test_sample_ids"]
    noise_seed = reference["evaluation_noise_seed"]
    identity = reference["dataset"]
    if (read_json(run / "run.json")["exit_code"] != 0 or read_json(evaluation / "run.json")["exit_code"] != 0
            or metadata["identity"] != identity or metadata["test_sample_ids"] != ids
            or metadata["paired_noise_seed"] != noise_seed or config["seed"] != seed
            or read_json(run / "channel_audit.json") != audit):
        raise ValueError(f"The completed evaluation for seed {seed} differs from the audited protocol")

    names = {"matched": "matched", "mismatch": "test"}
    profiles = config["resolved_channels"]
    if (profiles.keys() != set(EVALUATION) or profiles["awgn"]["kind"] != "awgn"
            or any(profiles[label] != audit["windows"][window]["profile"] for label, window in names.items())):
        raise ValueError(f"The held-out channel profiles changed for seed {seed}")
    rows = read_observations(run, "evaluation", architecture=reference["task_architecture"])
    expected = set(product(TRAINING, MODELS, EVALUATION, reference["test_snrs_db"]))
    if len(rows) != len(expected) or {condition(row) for row in rows} != expected or any(
            row["train_seed"] != seed or row["k"] != reference["k"] or int(row["noise_seed"]) != noise_seed
            or row["dataset_type"] != identity["type"] or row["test_manifest_sha256"] != identity["manifest_sha256"]
            or float(row["train_snr_db"]) != reference["train_snr_db"] or int(row["images"]) != len(ids)
            or row["channel_provenance"] != profiles[row["evaluation_channel"]]["provenance"]
            or row["channel_window"] != names.get(row["evaluation_channel"], "")
            or not abs(float(row["mean_tx_power"]) - 1.) <= 2e-6 for row in rows):
        raise ValueError(f"The Stage 6 sweep is incomplete or inconsistent for seed {seed}")

    orders = defaultdict(list)
    for frame in read_csv(evaluation / "per_frame.csv"):
        orders[condition(frame)].append(frame["sample_id"])
    if orders.keys() != expected or any(order != ids for order in orders.values()):
        raise ValueError(f"One of the conditions for seed {seed} evaluated different test frames")
    checkpoints = verified_checkpoints(run, rows, metadata, config, audit, previous)
    prior_metrics = {condition(row): tuple(row[field] for field in METRICS)
                     for row in read_observations(prior, "evaluation", architecture=reference["task_architecture"])}
    repeated = {condition(row): tuple(row[field] for field in METRICS) for row in rows
                if row["training"] == row["evaluation_channel"] == "awgn"}
    return rows, {"checkpoint_validation": checkpoints, "stage5_awgn_metrics_equal": repeated == prior_metrics,
                  "per_frame_rows": sum(map(len, orders.values()))}


def paired_deltas(rows, seeds, snrs):
    index = {(row["train_seed"], *condition(row)): row for row in rows}

    def difference(effect, before, after):
        result = {"effect": effect, "train_seed": after["train_seed"], "k": after["k"],
                  "test_snr_db": after["test_snr_db"]}
        for key in ("training", "model", "evaluation_channel", "pipeline_iou"):
            result[f"reference_{key}"] = before[key]
            result[f"comparison_{key}"] = after[key]
        for field in METRICS:
            x, y = before[field], after[field]
            result[f"delta_{field}"] = y - x if x is not None and y is not None else None
        return result

    pairs = []
    for seed, snr in product(seeds, snrs):
        for training, channel in product(TRAINING, EVALUATION):
            pairs.append(difference("P_minus_M1", index[seed, training, "image", channel, snr],
                                    index[seed, training, "semantic", channel, snr]))
        for training, model in product(TRAINING, MODELS):
            pairs.append(difference("late_minus_nominal", index[seed, training, model, "matched", snr],
                                    index[seed, training, model, "mismatch", snr]))
        for model, channel in product(MODELS, EVALUATION):
            pairs.append(difference("Black_training_minus_AWGN_training", index[seed, "awgn", model, channel, snr],
                                    index[seed, "black_surrogate", model, channel, snr]))
    return pairs


def seed_statistics(rows, axes, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[axis] for axis in axes)].append(row)
    return [{**dict(zip(axes, key)), "seed_count": len(group), **statistics(group, fields)}
            for key, group in groups.items()]


def trace_packets(audit, reference):
    """Record effective snapshot support using the channel's own offset draw."""
    ids = reference["test_sample_ids"]
    seed = reference["evaluation_noise_seed"]
    path_seeds = [sample_seed(seed, identifier, "propagation") for identifier in ids]
    k = reference["k"]
    rows = []
    for label, name in (("matched", "matched"), ("mismatch", "test")):
        window = audit["windows"][name]
        profile = window["profile"]
        bank = CIRBank.load(profile["bank_path"], profile["bank_sha256"])
        begin, end = window["snapshot_indices"]
        span = (k - 1) * bank.fs_time / bank.symbol_rate
        for identifier, path_seed, start in zip(ids, path_seeds, bank.packet_start_indices(k, path_seeds)):
            first = begin + start
            last = first + math.ceil(span)
            if not begin <= first <= last < end:
                raise ValueError(f"Packet for {identifier} exceeds the held-out CIR snapshots")
            rows.append({"sample_id": identifier, "evaluation_channel": label, "window": name, "k": k,
                         "first_snapshot_index": first, "last_snapshot_index_inclusive": last,
                         "first_snapshot_time_s": first / bank.fs_time,
                         "last_symbol_time_s": (first + span) / bank.fs_time,
                         "propagation_seed": path_seed, "complex_noise_seed": sample_seed(seed, identifier, "noise"),
                         "channel_provenance": profile["provenance"]})
    return rows


def summarize(root, stage5, out, seeds):
    reference = read_json(stage5 / "comparison/evaluation_summary.json")
    audit = read_json(root / f"seed{seeds[0]}/channel_audit.json")
    if digest(audit["channel_profile"]) != audit["channel_profile_sha256"]:
        raise ValueError("The Stage 3 audit has changed since Stage 6 training")
    rows, checks = [], {}
    for seed in seeds:
        observations, checks[seed] = checked_seed(root, stage5, reference, audit, seed)
        rows.extend(observations)
    pairs = paired_deltas(rows, seeds, reference["test_snrs_db"])
    observation_axes = ("dataset_type", "k", "training", "model", "evaluation_channel", "test_snr_db", "channel_provenance")
    pair_axes = ("effect", "k", "test_snr_db", "reference_training", "comparison_training", "reference_model",
                 "comparison_model", "reference_evaluation_channel", "comparison_evaluation_channel")
    packets = trace_packets(audit, reference)
    source = read_json(Path(audit["channel_profile"]))
    windows = [{**row, "first_snapshot": audit["windows"][row["window"]]["snapshot_indices"][0],
                "end_snapshot_exclusive": audit["windows"][row["window"]]["snapshot_indices"][1],
                "bank_sha256": audit["windows"][row["window"]]["profile"]["bank_sha256"],
                "normalized_mean_tap_power": json.dumps(audit["windows"][row["window"]]["profile"]["normalized_mean_tap_power"])}
               for row in source["validation"]["window_diagnostics"]]
    with run_directory(out, torch.device("cpu")) as out:
        write_csv(out / "metrics.csv", rows)
        write_csv(out / "seed_summary.csv", seed_statistics(rows, observation_axes, METRICS))
        write_csv(out / "paired_deltas.csv", pairs)
        write_csv(out / "paired_summary.csv", seed_statistics(pairs, pair_axes, tuple(f"delta_{f}" for f in METRICS)))
        write_csv(out / "channel_windows.csv", windows)
        write_csv(out / "paired_cir_packets.csv", packets)
        mismatch_figure(rows, out / "mismatch_heatmap.png",
                        synthetic=reference["dataset"]["type"] == "SYNTHETIC_TEST",
                        training_titles={"awgn": "AWGN training", "black_surrogate": "Black surrogate training"})
        json_file(out / "evaluation_summary.json", {
            "dataset": reference["dataset"], "test_sample_ids": reference["test_sample_ids"],
            "training_seeds": seeds, "training_channels": list(TRAINING), "evaluation_channels": list(EVALUATION),
            "k": reference["k"], "train_snr_db": reference["train_snr_db"], "test_snrs_db": reference["test_snrs_db"],
            "evaluation_noise_seed": reference["evaluation_noise_seed"], "metrics_rows": len(rows),
            "per_frame_rows": sum(check["per_frame_rows"] for check in checks.values()), "paired_rows": len(pairs),
            "packet_trace_rows": len(packets), "checks_by_seed": checks, "channel_audit": audit})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("results/stage6"))
    cli.add_argument("--stage5", type=Path, default=Path("results/stage5"))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = cli.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        cli.error("Training seeds must be distinct")
    out = args.out or args.runs / "comparison"
    summarize(args.runs, args.stage5, out, args.seeds)
    print(out)


if __name__ == "__main__":
    main()
