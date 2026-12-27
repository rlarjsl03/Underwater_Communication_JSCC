"""Image reconstruction metrics with a fixed [0, 1] data range."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as functional


def _validate_images(reference: torch.Tensor, estimate: torch.Tensor) -> None:
    if reference.shape != estimate.shape or reference.ndim != 4:
        raise ValueError("reference and estimate must share shape [batch, channels, height, width]")
    if not reference.is_floating_point() or not estimate.is_floating_point():
        raise ValueError("image metrics require floating-point tensors")


def mse_per_image(reference: torch.Tensor, estimate: torch.Tensor) -> torch.Tensor:
    _validate_images(reference, estimate)
    return (reference - estimate).square().flatten(1).mean(dim=1)


def psnr_per_image(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Return PSNR in dB for every image in a batch."""

    if data_range <= 0:
        raise ValueError("data_range must be positive")
    mse = mse_per_image(reference, estimate)
    peak = torch.as_tensor(data_range * data_range, dtype=mse.dtype, device=mse.device)
    return 10.0 * torch.log10(peak / mse.clamp_min(torch.finfo(mse.dtype).eps))


def _gaussian_kernel(
    window_size: int,
    sigma: float,
    channels: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    coordinates = torch.arange(window_size, dtype=dtype, device=device)
    coordinates = coordinates - (window_size - 1) / 2.0
    kernel_1d = torch.exp(-(coordinates.square()) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim_per_image(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Compute mean structural similarity (SSIM) for every image.

    The implementation uses an 11x11 Gaussian window by default and averages
    the local SSIM map over channels and spatial positions.
    """

    _validate_images(reference, estimate)
    if data_range <= 0 or sigma <= 0:
        raise ValueError("data_range and sigma must be positive")
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if min(reference.shape[-2:]) < window_size:
        raise ValueError("image dimensions must be at least window_size")

    channels = reference.shape[1]
    kernel = _gaussian_kernel(
        window_size,
        sigma,
        channels,
        reference.dtype,
        reference.device,
    )
    padding = window_size // 2

    def filter_image(image: torch.Tensor) -> torch.Tensor:
        padded = functional.pad(image, (padding, padding, padding, padding), mode="reflect")
        return functional.conv2d(padded, kernel, groups=channels)

    reference_mean = filter_image(reference)
    estimate_mean = filter_image(estimate)
    reference_mean_sq = reference_mean.square()
    estimate_mean_sq = estimate_mean.square()
    mean_product = reference_mean * estimate_mean

    reference_variance = (filter_image(reference.square()) - reference_mean_sq).clamp_min(0.0)
    estimate_variance = (filter_image(estimate.square()) - estimate_mean_sq).clamp_min(0.0)
    covariance = filter_image(reference * estimate) - mean_product

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2.0 * mean_product + c1) * (2.0 * covariance + c2)
    denominator = (reference_mean_sq + estimate_mean_sq + c1) * (
        reference_variance + estimate_variance + c2
    )
    score_map = numerator / denominator.clamp_min(torch.finfo(reference.dtype).eps)
    return score_map.flatten(1).mean(dim=1)


def summarize(values: list[float]) -> tuple[float, float]:
    """Return mean and sample standard deviation without requiring NumPy."""

    if not values:
        raise ValueError("cannot summarize an empty sequence")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance)
