"""Discover experiment CSVs and create result-backed dashboard artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recommend.sensitivity import enrich_metrics, summarize_sensitivity


def load_metric_files(root: str | Path) -> tuple[pd.DataFrame, list[str]]:
    base = Path(root)
    if not base.exists():
        return pd.DataFrame(), []
    files = sorted(path for path in base.rglob("metrics.csv") if path.is_file())
    frames: list[pd.DataFrame] = []
    used: list[str] = []
    for path in files:
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if frame.empty:
            continue
        frame["source_metrics_file"] = str(path.resolve())
        frames.append(frame)
        used.append(str(path.resolve()))
    return (pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()), used


def _line_plot(
    frame: pd.DataFrame,
    x: str,
    y: str,
    destination: Path,
    title: str,
    ylabel: str,
) -> bool:
    if x not in frame or y not in frame or frame[[x, y]].dropna().empty:
        return False
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    group_columns = [name for name in ("model", "eval_profile") if name in frame]
    if group_columns:
        for keys, group in frame.groupby(group_columns, dropna=False):
            group = group.sort_values(x)
            label = " / ".join(str(item) for item in (keys if isinstance(keys, tuple) else (keys,)))
            axis.plot(group[x], group[y], marker="o", label=label)
        axis.legend(fontsize=7)
    else:
        axis.plot(frame[x], frame[y], marker="o")
    axis.set_xlabel(x)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=170)
    plt.close(figure)
    return True


def analyze_experiment_results(
    results_root: str | Path,
    output_directory: str | Path | None = None,
) -> dict[str, Any]:
    frame, files = load_metric_files(results_root)
    if frame.empty:
        return {
            "status": "no_data",
            "message": "결과 데이터 없음",
            "metrics_files": [],
            "figures": [],
        }
    frame = enrich_metrics(frame)
    output = Path(output_directory or (Path(results_root) / "dashboard"))
    output.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []
    specifications = [
        ("snr_db", "psnr_mean_db", "psnr_vs_snr.png", "PSNR vs SNR", "PSNR (dB)"),
        ("snr_db", "ssim_mean", "ssim_vs_snr.png", "SSIM vs SNR", "SSIM"),
        ("channel_uses", "psnr_mean_db", "psnr_vs_channel_uses.png", "PSNR vs Channel Uses", "PSNR (dB)"),
        (
            "rms_delay_spread_s_derived",
            "psnr_mean_db",
            "delay_spread_vs_psnr.png",
            "Delay Spread vs PSNR",
            "PSNR (dB)",
        ),
        (
            "maximum_doppler_hz_derived",
            "psnr_mean_db",
            "doppler_spread_vs_psnr.png",
            "Doppler Proxy vs PSNR",
            "PSNR (dB)",
        ),
    ]
    for x, y, filename, title, ylabel in specifications:
        destination = output / filename
        if _line_plot(frame, x, y, destination, title, ylabel):
            figures.append(filename)

    if {"model", "eval_profile", "psnr_mean_db"}.issubset(frame.columns):
        pivot = frame.pivot_table(
            index="model",
            columns="eval_profile",
            values="psnr_mean_db",
            aggfunc="mean",
        )
        if not pivot.empty:
            figure, axis = plt.subplots(figsize=(max(6, 1.1 * len(pivot.columns)), max(3.5, 0.7 * len(pivot))))
            image = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
            axis.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=35, ha="right")
            axis.set_yticks(range(len(pivot.index)), pivot.index)
            for row in range(len(pivot.index)):
                for column in range(len(pivot.columns)):
                    value = pivot.iloc[row, column]
                    if np.isfinite(value):
                        axis.text(column, row, f"{value:.2f}", ha="center", va="center", color="white")
            figure.colorbar(image, ax=axis, label="Mean PSNR (dB)")
            axis.set_title("Channel mismatch heatmap")
            figure.tight_layout()
            destination = output / "channel_mismatch_heatmap.png"
            figure.savefig(destination, dpi=170)
            plt.close(figure)
            figures.append(destination.name)

    miou_column = next(
        (name for name in frame.columns if name.lower() in {"miou", "miou_mean", "mean_iou"}),
        None,
    )
    if miou_column and _line_plot(
        frame,
        "channel_uses",
        miou_column,
        output / "miou_vs_channel_uses.png",
        "mIoU vs Channel Uses",
        "mIoU",
    ):
        figures.append("miou_vs_channel_uses.png")

    sensitivity = summarize_sensitivity(frame)
    if "paper_result_eligible" in frame:
        eligibility = frame["paper_result_eligible"]
        eligibility = (
            eligibility
            if eligibility.dtype == bool
            else eligibility.astype(str).str.lower().eq("true")
        )
        eligible_count = int(eligibility.sum())
    else:
        eligible_count = None
    summary = {
        "status": "analyzed",
        "metrics_files": files,
        "row_count": len(frame),
        "figures": figures,
        "semantic_results_available": miou_column is not None,
        "sensitivity": sensitivity,
        "paper_result_eligible_rows": eligible_count,
    }
    (output / "results_analysis.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary

