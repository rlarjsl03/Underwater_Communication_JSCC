"""Verify and summarize the paired Stage 5 AWGN evaluations."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import _bootstrap  # noqa: F401
import torch

from analysis.task_results import awgn_snr_figures, read_observations
from data_adapters.subpipe_segmentation import json_file, write_csv
from experiment.task_runs import digest, read_yaml, run_directory


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def checked_seed(root, stage4, reference, seed):
    run = root / f"seed{seed}"
    evaluation = run / "evaluation"
    config = read_yaml(evaluation / "config_resolved.yaml")
    metadata = read_json(evaluation / "evaluation_summary.json")
    snrs = reference["test_snrs_db"]
    ids = reference["test_sample_ids"]
    noise_seed = reference["evaluation_noise_seed"]
    if (read_json(run / "run.json")["exit_code"] != 0 or config["seed"] != seed
            or metadata["test_sample_ids"] != ids or metadata["identity"] != reference["dataset"]
            or metadata["paired_noise_seed"] != noise_seed or config["test_snr_db"] != snrs):
        raise ValueError(f"Seed {seed} does not share the completed Stage 4 test protocol")

    expected = {"image": stage4 / f"seed{seed}/image/best.pt", "semantic": run / "semantic/best.pt"}
    used = {entry["model"]: Path(entry["path"]) for entry in config["evaluation"]["checkpoints"]}
    if {name: path.resolve() for name, path in used.items()} != {
            name: path.resolve() for name, path in expected.items()} or any(
            metadata["checkpoints"].get(path.as_posix()) != digest(path) for path in used.values()):
        raise ValueError(f"Evaluation checkpoint paths or SHA-256 differ for seed {seed}")

    rows = read_observations(run, "evaluation", architecture=config["task_architecture"])
    conditions = {(model, snr) for model in expected for snr in snrs}
    by_condition = {(row["model"], row["test_snr_db"]): row for row in rows}
    if by_condition.keys() != conditions or len(rows) != len(conditions) or any(
            row["train_seed"] != seed or row["k"] != reference["k"] or int(row["noise_seed"]) != noise_seed
            or row["channel_provenance"] != "CONTROLLED" or row["evaluation_channel"] != "awgn"
            or float(row["train_snr_db"]) != reference["train_snr_db"] or int(row["images"]) != len(ids)
            or row["test_manifest_sha256"] != reference["dataset"]["manifest_sha256"]
            or row["dataset_type"] != reference["dataset"]["type"]
            or not abs(float(row["mean_tx_power"]) - 1.) <= 2e-6 for row in rows):
        raise ValueError(f"Metrics for seed {seed} do not form a complete, paired AWGN sweep")
    frame_ids = defaultdict(list)
    for frame in read_csv(evaluation / "per_frame.csv"):
        frame_ids[frame["model"], float(frame["test_snr_db"])].append(frame["sample_id"])
    if frame_ids.keys() != conditions or any(ordered != ids for ordered in frame_ids.values()):
        raise ValueError(f"Per-frame order differs between Stage 4, M1 and P for seed {seed}")

    history = read_csv(run / "semantic/history.csv")
    best = max(history, key=lambda row: (float(row["val_pipeline_iou"] or -1), -float(row["val_loss"])))
    if any(int(row["best_epoch"]) != int(best["epoch"]) for row in rows if row["model"] == "semantic"):
        raise ValueError(f"P was evaluated at a different epoch from the validation optimum for seed {seed}")

    clean = {"dataset_type": reference["dataset"]["type"], "model": "clean", "train_seed": seed, "k": 0,
             "test_snr_db": None, **read_json(evaluation / "clean_reference.json")}
    pairs = []
    for snr in snrs:
        m1, p = (by_condition[model, snr] for model in ("image", "semantic"))
        pairs.append({"test_snr_db": snr, "train_seed": seed,
                      "m1_pipeline_iou": m1["pipeline_iou"], "p_pipeline_iou": p["pipeline_iou"],
                      "pipeline_iou_delta": p["pipeline_iou"] - m1["pipeline_iou"],
                      "miou_delta": p["miou"] - m1["miou"]})
    proof = {"best_validation_epoch": int(best["epoch"]), "best_validation_pipeline_iou": float(best["val_pipeline_iou"]),
             "checkpoint_sha256": metadata["checkpoints"], "gradient_probe": (run / "gradient_probe.json").as_posix(),
             "frame_count_per_condition": len(ids)}
    return [clean, *rows], pairs, proof


def statistics(rows, fields):
    result = {}
    for field in fields:
        values = [float(row[field]) for row in rows if row[field] not in (None, "")]
        result[f"{field}_mean"] = mean(values) if values else None
        result[f"{field}_std"] = stdev(values) if len(values) > 1 else None
    return result


def summarize(root, stage4, out, seeds):
    reference = read_json(stage4 / "evaluation/evaluation_summary.json")
    rows, pairs, proofs = [], [], {}
    for seed in seeds:
        metrics, deltas, proofs[seed] = checked_seed(root, stage4, reference, seed)
        rows.extend(metrics)
        pairs.extend(deltas)
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["test_snr_db"]].append(row)
    fields = ("pipeline_iou", "miou", "psnr_db", "ssim", "mean_tx_power")
    summary = [{"dataset_type": reference["dataset"]["type"], "model": model, "test_snr_db": snr,
                "k": group[0]["k"], "seed_count": len(group), **statistics(group, fields)}
               for (model, snr), group in groups.items()]
    delta_summary = [{"test_snr_db": snr, "seed_count": len(seeds), **statistics(
        [row for row in pairs if row["test_snr_db"] == snr], ("pipeline_iou_delta", "miou_delta"))}
                     for snr in reference["test_snrs_db"]]
    clean = groups["clean", None]
    awgn = [row for row in rows if row["model"] != "clean"]
    with run_directory(out, torch.device("cpu")) as out:
        write_csv(out / "metrics.csv", rows)
        write_csv(out / "seed_summary.csv", summary)
        write_csv(out / "paired_deltas.csv", pairs)
        write_csv(out / "paired_summary.csv", delta_summary)
        figures = awgn_snr_figures(awgn, out, clean=mean(row["pipeline_iou"] for row in clean),
                                   synthetic=reference["dataset"]["type"] == "SYNTHETIC_TEST")
        json_file(out / "evaluation_summary.json", {**reference, "training_seeds": seeds,
                  "metrics_rows": len(rows), "per_frame_rows": len(awgn) * len(reference["test_sample_ids"]),
                  "paired_rows": len(pairs), "checks_by_seed": proofs, "figures": [file.name for file in figures]})
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("results/stage5"))
    cli.add_argument("--stage4", type=Path, default=Path("results/stage4"))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = cli.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        cli.error("Training seeds must be distinct")
    summarize(args.runs, args.stage4, args.out or args.runs / "comparison", args.seeds)
    print(args.out or args.runs / "comparison")


if __name__ == "__main__":
    main()
