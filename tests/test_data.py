import torch

from src.data import SyntheticImages


def test_synthetic_smoke_images_are_reproducible_and_bounded():
    first = SyntheticImages(count=4, seed=42)
    second = SyntheticImages(count=4, seed=42)
    assert torch.equal(first.images, second.images)
    assert first.images.shape == (4, 3, 128, 128)
    assert float(first.images.min()) >= 0.0
    assert float(first.images.max()) <= 1.0
