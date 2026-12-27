"""Analysis of official measured-noise model parameters and generated samples."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis

from analysis.provenance import ParameterRecord, ValueOrigin, jsonable
from data_adapters.uwa_channels import generate_noise, inspect_noise, load_noise_beta


def analyze_noise_model(
    path: str,
    *,
    sample_count: int = 1 << 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Inspect alpha/beta and use official ``noisegen`` for a PSD realization.

    The resulting PSD is explicitly labelled as generated from measured model
    coefficients.  It is not represented as a raw hydrophone recording.
    """

    if sample_count < 4096:
        raise ValueError("sample_count must be at least 4096")
    info = inspect_noise(path)
    beta, values = load_noise_beta(path)
    receiver_count = beta.shape[0]
    alpha = values["alpha"]
    pseudo_power = np.sum(np.abs(beta) ** alpha, axis=(1, 2)) ** (2.0 / alpha)
    generated = generate_noise(
        path,
        (sample_count, receiver_count),
        values["Fs"],
        list(range(receiver_count)),
        seed=seed,
    )
    nperseg = min(4096, sample_count)
    frequency, density = welch(
        generated,
        fs=values["Fs"],
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
        axis=0,
    )
    mean_density = np.mean(density, axis=1)
    absolute = np.abs(generated).reshape(-1)
    median_abs = float(np.median(absolute))
    q99 = float(np.quantile(absolute, 0.99))
    in_band = (frequency >= values["fc"] - values["R"] / 2.0) & (
        frequency <= values["fc"] + values["R"] / 2.0
    )
    total_area = float(np.trapezoid(mean_density, frequency))
    band_area = float(np.trapezoid(mean_density[in_band], frequency[in_band]))
    gaussian = bool(np.isclose(alpha, 2.0))
    result = {
        "metadata": info,
        "receiver_count": receiver_count,
        "beta_shape_canonical": list(beta.shape),
        "per_receiver_expected_pseudo_power": pseudo_power,
        "pseudo_power_sum": float(pseudo_power.sum()),
        "alpha": alpha,
        "distribution": "Gaussian" if gaussian else "symmetric alpha-stable",
        "variance_defined": gaussian,
        "generated_sample": {
            "sample_count": sample_count,
            "seed": seed,
            "sample_rate_hz": values["Fs"],
            "frequency_hz": frequency,
            "mean_psd": mean_density,
            "in_band_power_fraction": band_area / total_area if total_area > 0 else None,
            "in_band_power": band_area if gaussian and in_band.sum() >= 2 else None,
            "total_power": total_area if gaussian else None,
            "absolute_q99_to_median_ratio": q99 / median_abs if median_abs > 0 else None,
            "sample_excess_kurtosis": (
                float(kurtosis(generated.reshape(-1), fisher=True, bias=False))
                if gaussian
                else None
            ),
            "origin": ValueOrigin.GENERATED_FROM_MEASURED_MODEL.value,
        },
        "interpretation": (
            "alpha and beta are fitted/measured-model metadata. The plotted PSD is one "
            "reproducible noisegen realization, not raw measured noise. For alpha<2, "
            "variance and conventional power PSD do not exist in the usual sense."
        ),
    }
    return jsonable(result)


def noise_parameter_records(result: dict[str, Any], source: str) -> list[dict[str, Any]]:
    metadata = result["metadata"]
    generated = result["generated_sample"]
    records = [
        ParameterRecord(
            "Noise Alpha",
            result["alpha"],
            "dimensionless",
            ValueOrigin.METADATA,
            "high",
            f"{source}:alpha",
            "Symmetric alpha-stable characteristic exponent.",
            "For alpha<2, variance is undefined.",
        ),
        ParameterRecord(
            "Noise Beta / Pseudo-Power",
            {
                "beta_shape": result["beta_shape_canonical"],
                "per_receiver": result["per_receiver_expected_pseudo_power"],
                "sum": result["pseudo_power_sum"],
            },
            "normalized model coefficients",
            ValueOrigin.METADATA,
            "high",
            f"{source}:beta",
            "Pi=(sum_jk |beta_ij(k)|^alpha)^(2/alpha)",
        ),
        ParameterRecord(
            "Noise PSD",
            {
                "sample_rate_hz": generated["sample_rate_hz"],
                "in_band_power_fraction": generated["in_band_power_fraction"],
                "realization_seed": generated["seed"],
            },
            "power/Hz (relative normalization)",
            ValueOrigin.GENERATED_FROM_MEASURED_MODEL,
            "medium",
            source,
            "Welch PSD of official noisegen output using measured alpha/beta model.",
            result["interpretation"],
        ),
        ParameterRecord(
            "Acoustic Bandwidth",
            metadata["bandwidth_hz"],
            "Hz",
            ValueOrigin.METADATA,
            "high",
            f"{source}:R",
            limitations="Noise-file R is bandwidth, not symbol rate.",
        ),
    ]
    return [record.to_dict() for record in records]

