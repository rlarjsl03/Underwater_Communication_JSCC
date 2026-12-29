"""Deterministic optical stress on normalized SubPipe RGB inputs."""

import torch
from torch.utils.data import Dataset


BACKSCATTER_RGB = (0.15, 0.45, 0.55)
LEVELS = {
    "L0": (1.00, "Original Underwater Image"),
    "L1": (0.85, "Mild Synthetic Degradation"),
    "L2": (0.70, "Moderate Synthetic Degradation"),
    "L3": (0.55, "Severe Synthetic Degradation"),
}


def degrade_rgb(image: torch.Tensor, level: str) -> torch.Tensor:
    """Blend a floating-point CHW RGB image in [0, 1] with fixed backscatter."""
    if level not in LEVELS:
        raise ValueError(f"unknown synthetic turbidity level: {level}")
    if image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point():
        raise ValueError("expected a normalized floating-point RGB tensor [3,H,W]")
    transmittance, _ = LEVELS[level]
    if transmittance == 1.0:
        return image
    backscatter = image.new_tensor(BACKSCATTER_RGB)[:, None, None]
    return (transmittance * image + (1 - transmittance) * backscatter).clamp(0, 1)


class TurbidityDataset(Dataset):
    """Transform the evaluation image while preserving the sample and mask contract."""

    def __init__(self, base: Dataset, level: str):
        if level not in LEVELS:
            raise ValueError(f"unknown synthetic turbidity level: {level}")
        if getattr(base, "augment", False):
            raise ValueError("synthetic turbidity evaluation requires augmentation disabled")
        self.base = base
        self.level = level

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        return {**sample, "image": degrade_rgb(sample["image"], self.level)}
