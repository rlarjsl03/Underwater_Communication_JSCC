"""Evaluate the Stage 4 M0 and M1 baselines and publish their task diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data_adapters.subpipe_segmentation import json_file, write_csv
from experiment.task_runs import (dataset, dataset_identity, digest, infer_batch, load_clean, loader, read_yaml,
                                  resolve_profile, run_directory, runtime, score)
from src.channels.surrogate import PairedChannel
from src.models.task import build_jscc


def checked_checkpoints(run, config, identity):
    """Read both weights and verify the recorded validation selection and M0 parent."""
    clean_path, image_path = run / "clean/best.pt", run / "image/best.pt"
    if clean_path.resolve() != Path(config["clean_checkpoint"]).resolve():
        raise ValueError(f"Expected {run} M1 to use its own Stage 4 M0 checkpoint")
    paths = {"clean": clean_path, "image": image_path}
    checkpoints = {kind: torch.load(path, map_location="cpu", weights_only=True) for kind, path in paths.items()}
    architecture = config["task_architecture"]
    profile = resolve_profile(config["train_channel"])
    if profile["kind"] != "awgn":
        raise ValueError("Stage 4 expects the AWGN image baseline")
    clean_sha = digest(clean_path)
    image = checkpoints["image"]
    if (image["k"] != config["k"] or image["channel"] != profile or image["train_snr_db"] != config["train_snr_db"]
            or image["clean_checkpoint_sha256"] != clean_sha):
        raise ValueError("M1 checkpoint does not match the agreed k, AWGN profile, SNR, or frozen M0")

    records = []
    histories = {}
    for kind, path in paths.items():
        ckpt = checkpoints[kind]
        if (ckpt["kind"] != kind or ckpt["seed"] != config["seed"] or ckpt["dataset"] != identity
                or ckpt["task_architecture"] != architecture):
            raise ValueError(f"Checkpoint kind, seed, data identity or architecture differs: {path}")
        status = json.loads(path.with_name("run.json").read_text(encoding="utf-8"))
        summary = json.loads(path.with_name("training_summary.json").read_text(encoding="utf-8"))
        sha = digest(path) if kind == "image" else clean_sha
        if status.get("exit_code") != 0 or summary["checkpoint_sha256"] != sha:
            raise ValueError(f"Training log or checkpoint hash failed integrity verification: {path}")
        with path.with_name("history.csv").open(encoding="utf-8", newline="") as handle:
            history = list(csv.DictReader(handle))
        if kind == "image":
            best = min(history, key=lambda row: float(row["val_loss"]))
            criterion = "min_validation_mse"
        else:
            best = max(history, key=lambda row: (float(row["val_pipeline_iou"] or -1), -float(row["val_loss"])))
            criterion = "max_validation_pipeline_iou_then_min_task_loss"
        if int(best["epoch"]) != ckpt["epoch"] or ckpt["epoch"] != summary["best_epoch"]:
            raise ValueError(f"Saved checkpoint epoch does not match validation history: {path}")
        histories[kind] = history
        records.append({"seed": ckpt["seed"], "model": kind, "best_epoch": ckpt["epoch"],
                        "train_images": summary["train_images"], "val_images": summary["val_images"],
                        "val_loss": float(best["val_loss"]), "val_pipeline_iou": best["val_pipeline_iou"],
                        "criterion": criterion, "checkpoint_sha256": sha, "path": path.as_posix()})
    return clean_path, image, records, histories, profile


def foreground_diagnostics(frames):
    intersection = sum(row["intersection_pipeline"] for row in frames)
    missed = sum(row["missed_pipeline"] for row in frames)
    false = sum(row["false_pipeline"] for row in frames)
    return {
        "pipeline_precision": intersection / (intersection + false) if intersection + false else None,
        "pipeline_recall": intersection / (intersection + missed) if intersection + missed else None,
        "intersection_pipeline": intersection, "missed_pipeline": missed, "false_pipeline": false,
    }


def _overlay(image, mask):
    rgb = image.permute(1, 2, 0).numpy().copy()
    selected = mask.numpy() == 1
    rgb[selected] = .45 * rgb[selected] + .55 * np.array([1., .61, .11])
    return rgb


@torch.inference_mode()
def _preview(out, data, clean, image, channel, snr, noise_seed, device, synthetic):
    indices = sorted({0, len(data) // 2, len(data) - 1})
    items = [data[i] for i in indices]
    ids = [item["sample_id"] for item in items]
    inputs = torch.stack([item["image"] for item in items]).to(device)
    clean_masks = clean(inputs).argmax(1).cpu()
    image_logits, reconstructed, _ = infer_batch("image", image, clean, inputs, channel, snr, ids, noise_seed)
    restored_masks = image_logits.argmax(1).cpu()
    reconstructed = reconstructed.cpu()
    columns = ("Original RGB", "Label overlay", "M0 prediction", f"M1 reconstruction\nAWGN {snr:g} dB",
               "M1 task prediction")
    figure, axes = plt.subplots(len(items), len(columns), figsize=(9.4, 1.92 * len(items) + .3),
                               layout="constrained", squeeze=False)
    if synthetic:
        figure.suptitle("SYNTHETIC TEST")
    for row, item in enumerate(items):
        rgb = item["image"]
        gallery = (rgb.permute(1, 2, 0).numpy(), _overlay(rgb, item["mask"]), _overlay(rgb, clean_masks[row]),
                   reconstructed[row].permute(1, 2, 0).numpy(), _overlay(rgb, restored_masks[row]))
        for index, (axis, panel) in enumerate(zip(axes[row], gallery)):
            axis.imshow(panel, vmin=0, vmax=1)
            axis.axis("off")
            if row == 0:
                axis.set_title(columns[index], fontsize=9)
        axes[row, 0].text(.04, .04, ids[row].split("/")[-1], transform=axes[row, 0].transAxes,
                          fontsize=7, color="white", bbox={"facecolor": "#182630", "alpha": .85, "pad": 2})
    figure.savefig(out / "heldout_baseline_examples.png", dpi=180)
    plt.close(figure)
    json_file(out / "heldout_baseline_examples.json",
              {"sample_ids": ids, "selection": "first, middle and last test index in manifest order",
               "columns": list(columns), "test_snr_db": snr, "noise_seed": noise_seed})


def _plot_history(out, histories, synthetic):
    figure, axes = plt.subplots(1, 2, figsize=(8.8, 3.3), layout="constrained")
    if synthetic:
        figure.suptitle("SYNTHETIC TEST")
    for axis, kind, field, ylabel in zip(
            axes, ("clean", "image"), ("val_pipeline_iou", "val_loss"),
            ("Validation pipeline IoU", "Validation reconstruction MSE")):
        for seed, history in histories.items():
            points = history[kind]
            axis.plot([int(row["epoch"]) for row in points],
                      [float(row[field]) if row[field] else np.nan for row in points], label=str(seed))
        axis.set(xlabel="Epoch", ylabel=ylabel)
        axis.grid(alpha=.2)
        axis.legend(title="Training seed", frameon=False)
    figure.savefig(out / "validation_curves.png", dpi=180)
    plt.close(figure)


def _summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset_type"], row["model"], row["test_snr_db"])].append(row)
    results = []
    for (scope, kind, snr), group in groups.items():
        summary = {"dataset_type": scope, "model": kind, "test_snr_db": snr, "training_seeds": len(group)}
        for field in ("pipeline_iou", "miou", "pipeline_precision", "pipeline_recall", "psnr_db", "ssim"):
            values = [row[field] for row in group if row[field] is not None]
            summary[f"{field}_mean"] = mean(values) if values else None
            summary[f"{field}_std"] = stdev(values) if len(values) > 1 else None
        results.append(summary)
    return results


def evaluate(root, output, seeds):
    first_config = read_yaml(root / f"seed{seeds[0]}/image/config_resolved.yaml")
    device = runtime(first_config)
    identity = dataset_identity(first_config["dataset"])
    synthetic = identity["type"] == "SYNTHETIC_TEST"
    architecture = first_config["task_architecture"]
    test_data = dataset(first_config["dataset"], "test")
    test_ids = [row["sample_id"] for row in test_data.rows]
    snrs = tuple(map(float, first_config["test_snr_db"]))
    if not snrs or len(set(snrs)) != len(snrs) or any(not math.isfinite(snr) for snr in snrs):
        raise ValueError("Need distinct finite test SNR settings")
    histories, rows, frames, checkpoints = {}, [], [], []
    with run_directory(output, device) as out:
        for seed in seeds:
            run = root / f"seed{seed}"
            config = read_yaml(run / "image/config_resolved.yaml")
            compared = ("task_architecture", "k", "train_snr_db", "train_channel", "test_snr_db",
                        "evaluation_noise_seed", "batch_size")
            if (config["seed"] != seed or dataset_identity(config["dataset"]) != identity
                    or any(config[key] != first_config[key] for key in compared)):
                raise ValueError(f"Seed {seed} does not share the same test protocol")
            clean_path, m1_checkpoint, proof, histories[seed], profile = checked_checkpoints(run, config, identity)
            checkpoints.extend(proof)
            clean = load_clean(clean_path, identity, device, architecture).eval().requires_grad_(False)
            image = build_jscc("image", config["k"], None, architecture).to(device)
            image.load_state_dict(m1_checkpoint["model"])
            image.eval()
            channel = PairedChannel(profile).to(device)
            noise_seed = int(config["evaluation_noise_seed"])
            batches = loader(test_data, config, "test")
            conditions = [("clean", None)] + [("image", snr) for snr in snrs]
            for kind, snr in conditions:
                if kind == "clean":
                    results, details, _ = score("clean", clean, None, batches, device, config, per_frame=True)
                else:
                    results, details, _ = score("image", image, clean, batches, device, config,
                                                 channel=channel, snr=snr, noise_seed=noise_seed, per_frame=True)
                if [row["sample_id"] for row in details] != test_ids:
                    raise ValueError("The evaluated samples differ from the common test ordering")
                key = {"dataset_type": identity["type"], "model": kind, "train_seed": seed, "test_snr_db": snr,
                       "channel": "untransmitted_rgb" if kind == "clean" else "awgn",
                       "k": 0 if kind == "clean" else config["k"]}
                rows.append({**key, **results, **foreground_diagnostics(details)})
                frames.extend({**key, **row} for row in details)
                print(f"seed {seed} {kind} {snr} dB | Pipeline IoU={results['pipeline_iou']}", flush=True)
            if seed == seeds[0]:
                _preview(out, test_data, clean, image, channel, float(config["train_snr_db"]), noise_seed, device,
                         synthetic)
        write_csv(out / "metrics.csv", rows)
        write_csv(out / "seed_summary.csv", _summarize(rows))
        write_csv(out / "per_frame.csv", frames)
        write_csv(out / "checkpoint_validation.csv", checkpoints)
        _plot_history(out, histories, synthetic)
        json_file(out / "evaluation_summary.json", {"dataset": identity, "task_architecture": architecture,
                                                    "test_sample_ids": test_ids, "training_seeds": seeds,
                                                    "k": first_config["k"], "train_snr_db": first_config["train_snr_db"],
                                                    "test_snrs_db": list(snrs), "metrics_rows": len(rows),
                                                    "per_frame_rows": len(frames), "evaluation_noise_seed":
                                                    first_config["evaluation_noise_seed"]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("results/stage4"))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = cli.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        cli.error("Training seeds must be distinct")
    evaluate(args.runs, args.out or args.runs / "evaluation", args.seeds)


if __name__ == "__main__":
    main()
