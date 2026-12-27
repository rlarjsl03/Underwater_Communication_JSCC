"""SUIM fallback adapter with strict official-test separation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from analysis.image_stats import discover_images, analyze_image_collection


OFFICIAL_URL = "https://irvlab.cs.umn.edu/resources/suim-dataset"
SUIM_RGB_CLASSES = {
    "BW_background": (0, 0, 0),
    "HD_human_divers": (0, 0, 255),
    "PF_plants": (0, 255, 0),
    "WR_wrecks": (0, 255, 255),
    "RO_robots": (255, 0, 0),
    "RI_reefs": (255, 0, 255),
    "FV_fish": (255, 255, 0),
    "SR_seafloor": (255, 255, 255),
}


def analyze_suim(
    root: str | Path,
    *,
    split: str = "train_val",
    symbol_rate: float = 2000.0,
) -> dict[str, Any]:
    if split not in {"train_val", "TEST"}:
        raise ValueError("SUIM split must be 'train_val' or 'TEST'")
    base = Path(root).resolve()
    split_root = base / split if (base / split).is_dir() else base
    images_root = split_root / "images"
    masks_root = split_root / "masks"
    images = discover_images(images_root)
    masks = discover_images(masks_root) if masks_root.is_dir() else []
    result = analyze_image_collection(
        images_root,
        images,
        mask_paths=masks,
        dataset_name="SUIM",
        official_test_data=split == "TEST",
        symbol_rate=symbol_rate,
    )
    result["adapter"] = {
        "official_url": OFFICIAL_URL,
        "split": split,
        "official_class_colors": SUIM_RGB_CLASSES,
        "official_counts": {"train_val": 1525, "TEST": 110},
        "policy": "Official TEST data may be evaluated but must never be used for training or model selection.",
    }
    return result

