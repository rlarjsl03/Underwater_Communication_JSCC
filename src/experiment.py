"""Reproducibility, metadata, and artifact helpers for experiments."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from typing import Iterable, Mapping

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import __version__ as pillow_version
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)
    try:
        torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)
    except AttributeError:
        pass


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def write_json(path: str | Path, payload: Mapping[str, object]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: str | Path, rows: Iterable[Mapping[str, object]]) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError("cannot write an empty CSV")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(materialized[0].keys()))
        writer.writeheader()
        writer.writerows(materialized)


def git_commit_hash(project_root: str | Path = ".") -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None


def environment_metadata(project_root: str | Path = ".") -> dict[str, object]:
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "numpy": np.__version__,
        "pillow": pillow_version,
        "matplotlib": matplotlib.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_names": [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ],
        "git_commit": git_commit_hash(project_root),
        "command": " ".join(sys.argv),
        "working_directory": str(Path.cwd().resolve()),
        "pid": os.getpid(),
    }


def plot_training_history(rows: list[Mapping[str, float]], destination: str | Path) -> None:
    epochs = [int(row["epoch"]) for row in rows]
    train_mse = [float(row["train_mse"]) for row in rows]
    validation_mse = [float(row["val_mse"]) for row in rows]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(epochs, train_mse, marker="o", label="Train MSE")
    axis.plot(epochs, validation_mse, marker="o", label="Validation MSE")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE")
    axis.set_title("Simplified DeepJSCC Training")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def save_reconstruction_grid(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    destination: str | Path,
    synthetic: bool,
    maximum_images: int = 4,
) -> None:
    count = min(maximum_images, reference.shape[0])
    reference_np = reference[:count].detach().cpu().permute(0, 2, 3, 1).numpy()
    estimate_np = estimate[:count].detach().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()
    figure, axes = plt.subplots(
        2,
        count,
        figsize=(max(6.4, 3.2 * count), 6.4),
        squeeze=False,
    )
    for index in range(count):
        axes[0, index].imshow(reference_np[index])
        axes[0, index].set_title("Original")
        axes[1, index].imshow(estimate_np[index])
        axes[1, index].set_title("Reconstruction")
        axes[0, index].axis("off")
        axes[1, index].axis("off")
    title = "Simplified DeepJSCC"
    if synthetic:
        title += " — SYNTHETIC SMOKE TEST (NOT FOR PAPER)"
    figure.suptitle(title, fontsize=11, wrap=True)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(destination, dpi=160)
    plt.close(figure)
