"""Summarize completed semantic segmentation observations for the paper."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_adapters.subpipe_segmentation import write_csv
from recommend.parameter_profiles import CANDIDATE_K, SNR_DB


MODEL = {"image": "M1 · Image DeepJSCC", "semantic": "P · Semantic JSCC"}
INK = {"image": "#c26b19", "semantic": "#007587"}
TESTING = {"awgn": "AWGN", "matched": "Nominal holdout", "mismatch": "Late holdout"}


def _metric_rows(path, architecture):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"dataset_type", "pipeline_iou", "model"} <= set(reader.fieldnames or []):
            return
        for row in reader:
            if row.get("task_architecture", "plain_cnn") != architecture:
                continue
            for key in ("pipeline_iou", "miou", "psnr_db", "ssim", "test_snr_db"):
                row[key] = float(row[key]) if row.get(key) else None
            row["k"] = int(row["k"])
            row["train_seed"] = int(row["train_seed"])
            row["metrics_file"] = path.as_posix()
            yield row


def read_observations(root, name, architecture="unet"):
    return [row for path in sorted((Path(root) / name).rglob("metrics.csv")) for row in _metric_rows(path, architecture)]


def manuscript_observations(root, name, architecture="unet"):
    """Use the finished review for k=1024 and retain compatible independent k sweeps."""
    root = Path(root)
    legacy = [row for row in read_observations(root, name, architecture) if row["dataset_type"] != "SYNTHETIC_TEST"]
    reviewed = {"exp1": root / "stage5/comparison", "exp2": root / "stage6/comparison"}.get(name)
    if reviewed is None or not (reviewed / "metrics.csv").is_file() or not (reviewed / "run.json").is_file():
        return legacy
    log = json.loads((reviewed / "run.json").read_text(encoding="utf-8"))
    if log.get("exit_code") != 0 or log.get("status") != "DONE":
        return legacy
    verified = [row for row in _metric_rows(reviewed / "metrics.csv", architecture)
                if row["dataset_type"] != "SYNTHETIC_TEST" and row["model"] in MODEL]
    if not verified:
        return legacy
    if name == "exp2":
        return verified
    scopes = {(row["dataset_type"], row["test_manifest_sha256"]) for row in verified}
    budgets = {row["k"] for row in verified}
    return verified + [row for row in legacy if row["k"] not in budgets
                       and (row["dataset_type"], row["test_manifest_sha256"]) in scopes]


def _save(fig, path, vector=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    if vector:
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _point_stats(rows, field, axis):
    grouped = {}
    for row in rows:
        if row[field] is None:
            continue
        key = row[axis]
        seed = row["train_seed"]
        values = grouped.setdefault(key, {})
        if seed in values and values[seed] != row[field]:
            raise ValueError(f"Multiple unlike observations share {key}, seed {seed}")
        values[seed] = row[field]
    series = []
    for axis_value, by_seed in sorted(grouped.items()):
        samples = list(by_seed.values())
        series.append((axis_value, mean(samples), stdev(samples) if len(samples) > 1 else None))
    return series


def _curve(ax, rows, field, axis, model):
    selected = [row for row in rows if row["model"] == model]
    points = _point_stats(selected, field, axis)
    if points:
        x, y, error = zip(*points)
        ax.plot(x, y, "o-", label=MODEL[model], color=INK[model], linewidth=2.1, markersize=5)
        if all(value is not None for value in error):
            ax.errorbar(x, y, yerr=error, color=INK[model], linewidth=1, linestyle="none", capsize=3)


def _figure_curve(rows, path, *, field, axis, xlabel, ylabel, clean=None, vector=False, synthetic=False):
    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
    for model in MODEL:
        _curve(ax, rows, field, axis, model)
    if clean is not None:
        ax.axhline(clean, color="#58626d", linestyle="--", linewidth=1.3, label="M0 · Clean RGB")
    values = sorted({row[axis] for row in rows})
    ax.set(xlabel=xlabel, ylabel=ylabel, xticks=values)
    if synthetic:
        ax.set_title("SYNTHETIC TEST")
    if field == "pipeline_iou":
        ax.set_ylim(0, 1)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color="#dbe3e6", linewidth=.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="best")
    _save(fig, path, vector=vector)


def awgn_snr_figures(rows, output, *, clean=None, synthetic=False):
    """Plot a single channel-use budget across the receive SNR grid."""
    path = output / "iou_vs_snr.png"
    _figure_curve(rows, path, field="pipeline_iou", axis="test_snr_db", xlabel="Receive SNR (dB)",
                  ylabel="Pipeline IoU", clean=clean, vector=True, synthetic=synthetic)
    files = [path]
    for field, label, filename in (("psnr_db", "PSNR (dB)", "reconstruction_psnr.png"),
                                   ("ssim", "SSIM", "reconstruction_ssim.png")):
        reconstruction = [row for row in rows if row["model"] == "image" and row[field] is not None]
        if reconstruction:
            path = output / filename
            _figure_curve(reconstruction, path, field=field, axis="test_snr_db", xlabel="Receive SNR (dB)",
                          ylabel=label, synthetic=synthetic)
            files.append(path)
    return files


def mismatch_figure(rows, path, *, synthetic=False, training_titles=None):
    panels = [(title, [row for row in rows if row["training"] == training])
              for training, title in training_titles.items()] if training_titles else [(None, rows)]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0 if len(panels) == 1 else 10.8, 4.1),
                             layout="constrained", squeeze=False)
    axes = axes[0].tolist()
    snrs = sorted({row["test_snr_db"] for row in rows})
    channels = [name for name in TESTING if any(row["evaluation_channel"] == name for row in rows)]
    series = [(channel, model) for channel in channels for model in MODEL]
    labels = [f"{'M1' if model == 'image' else 'P'} · {TESTING[channel]}" for channel, model in series]
    for ax, (title, selected) in zip(axes, panels):
        matrix = []
        for channel, model in series:
            observations = [row for row in selected if row["evaluation_channel"] == channel and row["model"] == model]
            scores = {x: value for x, value, _ in _point_stats(observations, "pipeline_iou", "test_snr_db")}
            matrix.append([scores.get(snr, np.nan) for snr in snrs])
        image = ax.imshow(matrix, vmin=0., vmax=1., cmap="viridis", aspect="auto")
        for yi, line in enumerate(matrix):
            for xi, value in enumerate(line):
                ax.text(xi, yi, f"{value:.3f}" if np.isfinite(value) else "—",
                        ha="center", va="center", fontsize=9,
                        color="#121823" if np.isfinite(value) and value > .6 else "white")
        ax.set(xticks=range(len(snrs)), xticklabels=[f"{snr:g}" for snr in snrs],
               yticks=range(len(labels)), yticklabels=labels if ax is axes[0] else [], xlabel="Receive SNR (dB)")
        if title is not None:
            ax.set_title(title)
    if synthetic:
        fig.suptitle("SYNTHETIC TEST")
    fig.colorbar(image, ax=axes, label="Pipeline IoU")
    _save(fig, path, vector=True)


def build_results(root):
    root = Path(root)
    clean_rows = read_observations(root, "exp0")
    awgn_rows = read_observations(root, "exp1")
    acoustic_rows = read_observations(root, "exp2")
    all_rows = clean_rows + awgn_rows + acoustic_rows
    if not all_rows:
        return {"status": "NOT_AVAILABLE", "observations": 0, "figures": []}
    result_sets = {row["dataset_type"] for row in all_rows}
    if len(result_sets) != 1:
        raise ValueError("Use separate results roots for different dataset types")
    manifests = {row["test_manifest_sha256"] for row in awgn_rows + acoustic_rows}
    if len(manifests) > 1:
        raise ValueError("Comparison needs a common test manifest")
    synthetic = next(iter(result_sets)) == "SYNTHETIC_TEST"
    clean = mean([row["pipeline_iou"] for row in clean_rows
                  if row["pipeline_iou"] is not None]) if any(
        row["pipeline_iou"] is not None for row in clean_rows) else None
    files = []
    baseline = [row for row in awgn_rows if row["k"] == 1024 and row["evaluation_channel"] == "awgn"]
    if baseline:
        files.extend(awgn_snr_figures(baseline, root / "exp1/unet", clean=clean, synthetic=synthetic))
    at_ten = [row for row in awgn_rows if row["test_snr_db"] == 10 and row["evaluation_channel"] == "awgn"]
    if len({row["k"] for row in at_ten}) > 1:
        file = root / "exp1" / "unet" / "iou_vs_channel_uses.png"
        _figure_curve(at_ten, file, field="pipeline_iou", axis="k", xlabel="Complex channel uses per frame (k)",
                      ylabel="Pipeline IoU at receive SNR 10 dB", clean=clean, synthetic=synthetic)
        files.append(file)
    black = [row for row in acoustic_rows if row["training"] == "black_surrogate" and row["k"] == 1024]
    if black:
        file = root / "exp2" / "unet" / "mismatch_heatmap.png"
        mismatch_figure(black, file, synthetic=synthetic)
        files.append(file)

    matrix = [{"status": "SYNTHETIC_TEST" if synthetic else "OBSERVED", **row} for row in all_rows]
    for k in CANDIDATE_K:
        if k in {row["k"] for row in awgn_rows}:
            continue
        matrix.extend({"status": "CONDITION_ONLY", "model": model, "training": "awgn",
                       "evaluation_channel": "awgn", "k": k, "train_snr_db": 10., "test_snr_db": snr}
                      for model in MODEL for snr in SNR_DB)
    write_csv(root / "experiment_matrix.csv", matrix)
    aggregates = []
    for experiment, observations in (("exp0", clean_rows), ("exp1", awgn_rows), ("exp2", acoustic_rows)):
        by_condition = {}
        for row in observations:
            key = (row["model"], row.get("training"), row.get("evaluation_channel"), row["k"], row["test_snr_db"])
            by_condition.setdefault(key, {})[row["train_seed"]] = row
        for (model, training, condition, k, snr), seed_rows in by_condition.items():
            record = {"experiment": experiment, "model": model, "training": training, "condition": condition,
                      "k": k, "test_snr_db": snr, "training_seeds": ",".join(map(str, sorted(seed_rows))),
                      "seed_count": len(seed_rows), "status": "SYNTHETIC_TEST" if synthetic else "OBSERVED"}
            for field in ("pipeline_iou", "miou", "psnr_db", "ssim"):
                vals = [row[field] for row in seed_rows.values() if row[field] is not None]
                record[f"{field}_mean"] = mean(vals) if vals else None
                record[f"{field}_std"] = stdev(vals) if len(vals) > 1 else None
            aggregates.append(record)
    write_csv(root / "seed_metrics_summary.csv", aggregates)
    sensitivity = []
    for source_name, source in (("exp1", awgn_rows), ("exp2", acoustic_rows)):
        groups = {}
        for row in source:
            key = (row["training"], row["evaluation_channel"], row["k"], row["test_snr_db"], row["train_seed"])
            entry = groups.setdefault(key, {})
            entry[row["model"]] = row["pipeline_iou"]
        for (training, condition, k, snr, seed), group in sorted(groups.items()):
            m1, proposed = group.get("image"), group.get("semantic")
            sensitivity.append({"experiment": source_name, "status": "SYNTHETIC_TEST" if synthetic else "OBSERVED",
                                "effect": "P_minus_M1", "training": training, "condition": condition,
                                "k": k, "test_snr_db": snr, "train_seed": seed, "m1_iou": m1, "p_iou": proposed,
                                "iou_delta": proposed - m1 if m1 is not None and proposed is not None else None})
        if source_name == "exp2":
            for (training, condition, k, snr, seed), heldout in sorted(groups.items()):
                nominal = groups.get((training, "matched", k, snr, seed))
                if condition != "mismatch" or nominal is None:
                    continue
                for model in MODEL:
                    before, after = nominal.get(model), heldout.get(model)
                    if before is not None and after is not None:
                        sensitivity.append({"experiment": "exp2", "status": "OBSERVED" if not synthetic else "SYNTHETIC_TEST",
                                            "effect": "mismatch_minus_matched", "model": model,
                                            "training": training, "condition": "mismatch", "k": k,
                                            "test_snr_db": snr, "train_seed": seed,
                                            "nominal_iou": before, "mismatch_iou": after, "iou_delta": after - before})
        if source_name == "exp1":
            for (training, condition, k, snr, seed), current in sorted(groups.items()):
                reference = groups.get((training, condition, 1024, snr, seed))
                if k == 1024 or reference is None:
                    continue
                for model in MODEL:
                    before, after = reference.get(model), current.get(model)
                    if before is not None and after is not None:
                        sensitivity.append({"experiment": "exp1",
                                            "status": "OBSERVED" if not synthetic else "SYNTHETIC_TEST",
                                            "effect": "k_minus_1024", "model": model, "training": training,
                                            "condition": condition, "k": k, "test_snr_db": snr, "train_seed": seed,
                                            "reference_iou": before, "comparison_iou": after, "iou_delta": after - before})
    sensitivity.extend({"experiment": "exp1", "status": "CONDITION_ONLY", "effect": "planned_channel_uses",
                        "k": k, "condition": "awgn"} for k in CANDIDATE_K
                       if k not in {row["k"] for row in awgn_rows})
    write_csv(root / "parameter_sensitivity.csv", sensitivity)
    return {"status": "SYNTHETIC_TEST" if synthetic else "OBSERVED",
            "observations": len(all_rows), "figures": [p.as_posix() for p in files]}
