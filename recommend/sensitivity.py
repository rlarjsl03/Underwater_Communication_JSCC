"""Result-backed parameter sensitivity ranking without synthetic claims."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from analysis.provenance import jsonable


def _parse_sequence(value: Any) -> list[float]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(item) for item in value]
    if pd.isna(value):
        return []
    text = str(value).strip()
    try:
        decoded = json.loads(text)
        if isinstance(decoded, list):
            return [float(item) for item in decoded]
    except json.JSONDecodeError:
        pass
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def rms_delay_from_taps(delays_ms: Any, amplitudes: Any) -> float:
    delays = np.asarray(_parse_sequence(delays_ms), dtype=float) / 1000.0
    amps = np.asarray(_parse_sequence(amplitudes), dtype=float)
    if not len(delays) or len(delays) != len(amps) or np.sum(amps**2) <= 0:
        return float("nan")
    power = amps**2
    mean = float(np.sum(power * delays) / power.sum())
    return float(np.sqrt(np.sum(power * (delays - mean) ** 2) / power.sum()))


def enrich_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "delay_ms" in result and "relative_path_amplitudes" in result:
        result["rms_delay_spread_s_derived"] = [
            rms_delay_from_taps(delays, amplitudes)
            for delays, amplitudes in zip(result["delay_ms"], result["relative_path_amplitudes"])
        ]
    if {"speed_mps", "carrier_hz"}.issubset(result.columns):
        sound_speed = result["sound_speed_mps"] if "sound_speed_mps" in result else 1500.0
        result["maximum_doppler_hz_derived"] = (
            result["speed_mps"].astype(float).abs()
            * result["carrier_hz"].astype(float)
            / np.asarray(sound_speed, dtype=float)
        )
    if {"psnr_std_db", "num_images"}.issubset(result.columns):
        result["psnr_ci95_halfwidth_db"] = (
            1.96 * result["psnr_std_db"].astype(float) / np.sqrt(result["num_images"].astype(float))
        )
    return result


def standardized_ols_importance(
    frame: pd.DataFrame,
    *,
    target: str = "psnr_mean_db",
) -> dict[str, Any]:
    candidates = [
        "snr_db",
        "channel_uses",
        "rms_delay_spread_s_derived",
        "maximum_doppler_hz_derived",
    ]
    features = [name for name in candidates if name in frame and frame[name].nunique(dropna=True) > 1]
    if target not in frame or not features:
        return {
            "status": "insufficient_data",
            "ranking": [],
            "reason": "Target or varying numeric parameters are absent.",
        }
    clean = frame[[target] + features].apply(pd.to_numeric, errors="coerce").dropna()
    if len(clean) < len(features) + 3:
        return {
            "status": "insufficient_data",
            "ranking": [],
            "reason": f"Only {len(clean)} complete rows for {len(features)} features.",
        }
    x = clean[features].to_numpy(dtype=float)
    y = clean[target].to_numpy(dtype=float)
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0, ddof=1)
    y_std = y.std(ddof=1)
    valid = x_std > 0
    x = (x[:, valid] - x_mean[valid]) / x_std[valid]
    used = [name for name, keep in zip(features, valid) if keep]
    if not used or y_std <= 0:
        return {"status": "insufficient_data", "ranking": [], "reason": "No nonconstant outcome/features."}
    y_standard = (y - y.mean()) / y_std
    design = np.column_stack((np.ones(len(x)), x))
    coefficients, _, _, _ = np.linalg.lstsq(design, y_standard, rcond=None)
    prediction = design @ coefficients
    residual_sum = float(np.sum((y_standard - prediction) ** 2))
    total_sum = float(np.sum((y_standard - y_standard.mean()) ** 2))
    rows = [
        {
            "parameter": name,
            "standardized_coefficient": float(coefficient),
            "importance": float(abs(coefficient)),
            "direction": "PSNR increases" if coefficient > 0 else "PSNR decreases",
        }
        for name, coefficient in zip(used, coefficients[1:])
    ]
    rows.sort(key=lambda item: item["importance"], reverse=True)
    return {
        "status": "calculated",
        "ranking": rows,
        "r_squared": 1.0 - residual_sum / total_sum if total_sum > 0 else None,
        "row_count": len(clean),
        "origin": "experiment_result_calculated",
        "method": "absolute standardized multivariable OLS coefficient",
        "limitations": (
            "Associative ranking only. Correlated sweep variables, model family, profile categories and "
            "small sample sizes can change the ordering; it is not a causal attribution."
        ),
    }


def summarize_sensitivity(frame: pd.DataFrame) -> dict[str, Any]:
    enriched = enrich_metrics(frame)
    eligible_mask = None
    if "paper_result_eligible" in enriched:
        column = enriched["paper_result_eligible"]
        eligible_mask = column if column.dtype == bool else column.astype(str).str.lower().eq("true")
    paper_eligible = bool(eligible_mask.any()) if eligible_mask is not None else None
    ranking_frame = enriched[eligible_mask] if paper_eligible else enriched
    ranking = standardized_ols_importance(ranking_frame)
    if paper_eligible is False:
        ranking["paper_result_eligible"] = False
        ranking["origin"] = "synthetic_smoke_calculated"
        ranking["warning"] = "All available rows are synthetic smoke results; do not report the ranking as research evidence."
    elif paper_eligible is True:
        ranking["paper_result_eligible"] = True
        ranking["excluded_ineligible_rows"] = int((~eligible_mask).sum())
    return jsonable(
        {
            "row_count": len(enriched),
            "paper_result_eligible": paper_eligible,
            "importance": ranking,
            "available_metrics": list(enriched.columns),
            "semantic_metric_available": any(
                name.lower() in {"miou", "miou_mean", "mean_iou"} for name in enriched.columns
            ),
        }
    )

