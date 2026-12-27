"""Aggregate evaluation rows across independent training seeds."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.experiment import environment_metadata, write_csv, write_json
from src.metrics import summarize


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", action="append", required=True, help="Input metrics.csv; repeatable")
    parser.add_argument("--min-seeds", type=int, default=3)
    parser.add_argument(
        "--allow-fewer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow diagnostic aggregation with fewer than min-seeds",
    )
    parser.add_argument("--out-dir", default="results/seed_summary")
    args = parser.parse_args(argv)
    if args.min_seeds < 2:
        parser.error("min-seeds must be at least two")
    return args


def _read_rows(paths: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                materialized = list(csv.DictReader(handle))
        except FileNotFoundError as exc:
            raise SystemExit(f"metrics file not found: {path}") from exc
        if not materialized:
            raise SystemExit(f"metrics file is empty: {path}")
        for row in materialized:
            row["source_metrics"] = str(path.resolve())
            rows.append(row)
    return rows


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _plot(rows: list[dict[str, object]], destination: Path, synthetic: bool) -> None:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model_family"]), str(row["eval_profile"]))].append(row)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for (family, profile), group_rows in sorted(grouped.items()):
        ordered = sorted(group_rows, key=lambda row: float(row["snr_db"]))
        snrs = [float(row["snr_db"]) for row in ordered]
        label = f"{family} | {profile}"
        axes[0].errorbar(
            snrs,
            [float(row["psnr_seed_mean_db"]) for row in ordered],
            yerr=[float(row["psnr_seed_std_db"]) for row in ordered],
            marker="o",
            capsize=3,
            label=label,
        )
        axes[1].errorbar(
            snrs,
            [float(row["ssim_seed_mean"]) for row in ordered],
            yerr=[float(row["ssim_seed_std"]) for row in ordered],
            marker="o",
            capsize=3,
            label=label,
        )
    axes[0].set_ylabel("PSNR seed mean ± std (dB)")
    axes[1].set_ylabel("SSIM seed mean ± std")
    for axis in axes:
        axis.set_xlabel("SNR (dB)")
        axis.grid(True, alpha=0.3)
    title = "Independent-Seed Aggregate"
    if synthetic:
        title += " — SYNTHETIC DIAGNOSTIC (NOT FOR PAPER)"
    figure.suptitle(title)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    figure.tight_layout(rect=(0, 0.13, 1, 0.94))
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    input_rows = _read_rows(args.metrics)
    synthetic_values = {_as_bool(row.get("synthetic", "false")) for row in input_rows}
    if len(synthetic_values) != 1:
        raise SystemExit("synthetic and real evaluation rows must not be mixed")
    synthetic = synthetic_values.pop()

    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    key_fields = (
        "model_family",
        "train_channel",
        "train_snr_db",
        "eval_profile",
        "eval_mode",
        "snr_db",
    )
    for row in input_rows:
        if not row.get("model_family"):
            raise SystemExit(
                "metrics lack model_family; evaluate checkpoints as FAMILY@RUN=path before aggregation"
            )
        grouped[tuple(row[field] for field in key_fields)].append(row)

    aggregate_rows: list[dict[str, object]] = []
    insufficient: list[str] = []
    for key, group_rows in sorted(grouped.items()):
        rows_by_seed: dict[int, dict[str, str]] = {}
        for row in group_rows:
            try:
                training_seed = int(float(row["training_seed"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise SystemExit("every input row must record a numeric training_seed") from exc
            if training_seed in rows_by_seed:
                raise SystemExit(
                    f"duplicate row for seed {training_seed}, family {row['model_family']}, "
                    f"profile {row['eval_profile']}, SNR {row['snr_db']}"
                )
            rows_by_seed[training_seed] = row
        if len(rows_by_seed) < args.min_seeds:
            insufficient.append(
                f"{key[0]} / {key[3]} / {key[5]} dB: {len(rows_by_seed)} seed(s)"
            )

        ordered_rows = [rows_by_seed[seed] for seed in sorted(rows_by_seed)]
        mse_mean, mse_std = summarize([float(row["mse_mean"]) for row in ordered_rows])
        psnr_mean, psnr_std = summarize([float(row["psnr_mean_db"]) for row in ordered_rows])
        ssim_mean, ssim_std = summarize([float(row["ssim_mean"]) for row in ordered_rows])
        aggregate_rows.append(
            {
                **dict(zip(key_fields, key)),
                "num_seeds": len(rows_by_seed),
                "training_seeds": json.dumps(sorted(rows_by_seed)),
                "synthetic": synthetic,
                "paper_result_eligible": (not synthetic and len(rows_by_seed) >= args.min_seeds),
                "mse_seed_mean": mse_mean,
                "mse_seed_std": mse_std,
                "psnr_seed_mean_db": psnr_mean,
                "psnr_seed_std_db": psnr_std,
                "ssim_seed_mean": ssim_mean,
                "ssim_seed_std": ssim_std,
            }
        )

    if insufficient and not args.allow_fewer:
        preview = "\n".join(insufficient[:10])
        raise SystemExit(
            f"seed aggregation requires at least {args.min_seeds} seeds per condition:\n{preview}"
        )

    output_directory = Path(args.out_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    write_csv(output_directory / "metrics_seed_summary.csv", aggregate_rows)
    write_json(output_directory / "environment.json", environment_metadata())
    write_json(
        output_directory / "aggregation_config.json",
        {
            "command": " ".join(sys.argv),
            "input_metrics": [str(Path(path).resolve()) for path in args.metrics],
            "minimum_seeds": args.min_seeds,
            "allow_fewer": args.allow_fewer,
            "synthetic": synthetic,
            "paper_result_eligible": not synthetic and not insufficient,
            "insufficient_groups": insufficient,
        },
    )
    _plot(aggregate_rows, output_directory / "mean_std_vs_snr.png", synthetic)
    print(f"seed aggregate artifacts: {output_directory}")


if __name__ == "__main__":
    main()
