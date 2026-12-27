"""End-to-end measured UWA analysis, artifacts and reproducibility reports."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.cir_metrics import (
    DelayMetrics,
    NoiseFloorPolicy,
    analyze_delay_domain,
    calculate_delay_metrics,
    delay_parameter_records,
    distribution_summary,
)
from analysis.doppler import analyze_doppler_domain, doppler_parameter_records
from analysis.noise import analyze_noise_model, noise_parameter_records
from analysis.provenance import ParameterRecord, ValueOrigin, jsonable
from data_adapters.uwa_channels import (
    ZENODO_DOI,
    inspect_channel,
    inspect_noise,
    load_channel_arrays,
    official_unpack,
    open_channel,
    parameter_records,
)
from experiment.config_export import build_experiment_plan, export_plan_bundle
from recommend.parameter_rules import build_recommendation


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot_delay_artifacts(
    h: np.ndarray,
    fs_time_hz: float,
    snapshot_indices: np.ndarray,
    delay_metrics: DelayMetrics,
    output: Path,
) -> list[str]:
    generated: list[str] = []
    delay_ms = delay_metrics.delay_s * 1000.0
    time_s = snapshot_indices / fs_time_hz
    receiver = 0
    power = np.abs(h[:, receiver, :]) ** 2
    reference = max(float(power.max()), np.finfo(float).tiny)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    image = axis.imshow(
        10 * np.log10(power.T / reference + 1e-12),
        origin="lower",
        aspect="auto",
        extent=[time_s[0], time_s[-1], delay_ms[0], delay_ms[-1]],
        vmin=-45,
        vmax=0,
        cmap="viridis",
    )
    axis.set_xlabel("Recording time (s)")
    axis.set_ylabel("Stored delay (ms)")
    axis.set_title("Measured stored CIR power, receiver 0")
    figure.colorbar(image, ax=axis, label="Relative power (dB)")
    figure.tight_layout()
    destination = output / "cir_time_delay.png"
    figure.savefig(destination, dpi=170)
    plt.close(figure)
    generated.append(destination.name)

    pdp = delay_metrics.pdp
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.plot(delay_ms, 10 * np.log10(pdp / max(float(pdp.max()), 1e-30) + 1e-12))
    axis.set_xlabel("Stored delay (ms)")
    axis.set_ylabel("Average PDP (dB, peak-normalized)")
    axis.set_ylim(-50, 3)
    axis.set_title("Measured power-delay profile")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    destination = output / "pdp.png"
    figure.savefig(destination, dpi=170)
    plt.close(figure)
    generated.append(destination.name)

    valid_rms = delay_metrics.rms_delay_spread_s[np.isfinite(delay_metrics.rms_delay_spread_s)] * 1000
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.hist(valid_rms, bins=min(50, max(10, int(np.sqrt(len(valid_rms))))), alpha=0.85)
    axis.axvline(np.median(valid_rms), color="black", linestyle="--", label="Median")
    axis.set_xlabel("RMS delay spread (ms)")
    axis.set_ylabel("CIR snapshot count")
    axis.set_title("Noise-floor-aware measured delay spread")
    axis.legend()
    axis.grid(True, alpha=0.2)
    figure.tight_layout()
    destination = output / "rms_delay_distribution.png"
    figure.savefig(destination, dpi=170)
    plt.close(figure)
    generated.append(destination.name)

    energy = np.sum(np.abs(h) ** 2, axis=-1)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for receiver_index in range(energy.shape[1]):
        normalized = energy[:, receiver_index] / max(float(np.median(energy[:, receiver_index])), 1e-30)
        axis.plot(time_s, 10 * np.log10(normalized + 1e-12), linewidth=0.9, alpha=0.75)
    axis.set_xlabel("Recording time (s)")
    axis.set_ylabel("CIR energy / receiver median (dB)")
    axis.set_title("Measured channel gain variation (relative, not path loss)")
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    destination = output / "channel_variation.png"
    figure.savefig(destination, dpi=170)
    plt.close(figure)
    generated.append(destination.name)
    return generated


def _plot_doppler(result: dict[str, Any], output: Path) -> list[str]:
    spectrum = result["doppler_spectrum"]
    frequency = np.asarray(spectrum["frequency_hz"])
    psd = np.asarray(spectrum["psd"])
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.plot(frequency, 10 * np.log10(psd / max(float(psd.max()), 1e-30) + 1e-12))
    axis.set_xlabel("Doppler frequency (Hz)")
    axis.set_ylabel("PSD (dB, peak-normalized)")
    axis.set_title(
        f"Measured-channel Doppler spectrum (RMS spread {spectrum['spread_rms_hz']:.3g} Hz)"
    )
    axis.set_ylim(-50, 3)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    spectrum_path = output / "doppler_spectrum.png"
    figure.savefig(spectrum_path, dpi=170)
    plt.close(figure)

    correlation = result["temporal_correlation"]
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.plot(correlation["lag_s"], correlation["correlation_magnitude"])
    axis.axhline(correlation["threshold"], color="black", linestyle="--")
    axis.set_xlabel("Lag (s)")
    axis.set_ylabel("|Normalized temporal correlation|")
    axis.set_title("Measured channel temporal correlation")
    axis.set_ylim(0, 1.05)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    correlation_path = output / "temporal_correlation.png"
    figure.savefig(correlation_path, dpi=170)
    plt.close(figure)
    return [spectrum_path.name, correlation_path.name]


def _plot_noise(result: dict[str, Any], output: Path) -> str:
    sample = result["generated_sample"]
    frequency = np.asarray(sample["frequency_hz"])
    density = np.asarray(sample["mean_psd"])
    metadata = result["metadata"]
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.semilogy(frequency / 1000.0, density)
    lower = (metadata["carrier_hz"] - metadata["bandwidth_hz"] / 2) / 1000.0
    upper = (metadata["carrier_hz"] + metadata["bandwidth_hz"] / 2) / 1000.0
    axis.axvspan(lower, upper, color="0.85", zorder=0, label="Measured model band")
    axis.set_xlabel("Frequency (kHz)")
    axis.set_ylabel("Generated noise PSD (relative / Hz)")
    axis.set_title(f"Official noisegen realization (alpha={result['alpha']:g})")
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    destination = output / "noise_psd.png"
    figure.savefig(destination, dpi=170)
    plt.close(figure)
    return destination.name


def _official_unpack_validation(
    channel_path: str | Path,
    fs_delay_hz: float,
    fs_time_hz: float,
    policy: NoiseFloorPolicy,
    stored_metrics: DelayMetrics,
) -> tuple[dict[str, Any], np.ndarray]:
    """Reconstruct receiver 0 once and verify drift handling without double application."""

    with open_channel(channel_path) as channel:
        unpacked = official_unpack(fs_time_hz, [0], channel)
    # Official unpack returns [delay, receiver, time].
    physical = np.transpose(np.asarray(unpacked), (2, 1, 0))
    metrics = calculate_delay_metrics(physical, fs_delay_hz=fs_delay_hz, policy=policy)
    stored_receiver = distribution_summary(
        stored_metrics.rms_delay_spread_s[:, 0], fs_time_hz=fs_time_hz
    )
    unpacked_receiver = distribution_summary(
        metrics.rms_delay_spread_s[:, 0], fs_time_hz=fs_time_hz
    )
    result = {
        "official_api": "uwa_channels.unpack",
        "receiver_indices": [0],
        "output_axis_order": ["delay", "receiver", "time"],
        "output_shape": list(unpacked.shape),
        "target_time_sample_rate_hz": fs_time_hz,
        "stored_receiver0_rms_delay_s": stored_receiver,
        "unpacked_receiver0_rms_delay_s": unpacked_receiver,
        "median_absolute_difference_s": abs(
            unpacked_receiver["median"] - stored_receiver["median"]
        ),
        "application_policy": (
            "phi_hat phase and common delay drift were applied exactly once inside official unpack; "
            "the input was the stored drift-free h_hat."
        ),
        "interpretation": (
            "Common delay drift shifts the delay origin and should not materially change RMS delay "
            "spread; small differences can arise from spline interpolation and buffer boundaries."
        ),
    }
    return result, physical


def _plot_unpacked_cir(
    physical: np.ndarray,
    fs_time_hz: float,
    fs_delay_hz: float,
    output: Path,
) -> str:
    power = np.abs(physical[:, 0, :]) ** 2
    reference = max(float(power.max()), np.finfo(float).tiny)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    image = axis.imshow(
        10 * np.log10(power.T / reference + 1e-12),
        origin="lower",
        aspect="auto",
        extent=[0, (physical.shape[0] - 1) / fs_time_hz, 0, (physical.shape[2] - 1) / fs_delay_hz * 1e3],
        vmin=-45,
        vmax=0,
        cmap="viridis",
    )
    axis.set_xlabel("Recording time (s)")
    axis.set_ylabel("Unpacked delay-array index / fs_delay (ms)")
    axis.set_title("Official unpack reconstruction, receiver 0 (phi_hat applied once)")
    figure.colorbar(image, ax=axis, label="Relative power (dB)")
    figure.tight_layout()
    destination = output / "unpacked_cir_time_delay.png"
    figure.savefig(destination, dpi=170)
    plt.close(figure)
    return destination.name


def _snapshot_rows(
    metrics: DelayMetrics,
    fs_time_hz: float,
    snapshot_indices: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for time_index, source_index in enumerate(snapshot_indices):
        for receiver in range(metrics.valid.shape[1]):
            rows.append(
                {
                    "source_snapshot_index": int(source_index),
                    "time_s": float(source_index / fs_time_hz),
                    "receiver": receiver,
                    "valid": bool(metrics.valid[time_index, receiver]),
                    "rms_delay_spread_s": metrics.rms_delay_spread_s[time_index, receiver],
                    "mean_excess_delay_s": metrics.mean_excess_delay_s[time_index, receiver],
                    "maximum_significant_delay_s": metrics.maximum_significant_delay_s[time_index, receiver],
                    "first_significant_delay_s": metrics.first_significant_delay_s[time_index, receiver],
                    "last_significant_delay_s": metrics.last_significant_delay_s[time_index, receiver],
                    "significant_tap_count": int(metrics.significant_tap_count[time_index, receiver]),
                    "noise_floor_power": metrics.noise_floor_power[time_index, receiver],
                }
            )
    return rows


def _recommendation_markdown(recommendation: dict[str, Any]) -> str:
    lines = [
        "# JSCC Parameter Recommendation Report",
        "",
        f"Measured data available: **{recommendation['measured_data_available']}**",
        "",
        "SNR values in this report are controlled post-channel sweeps; they are not measured link SNR.",
        "",
        "## Profiles",
        "",
    ]
    for profile in recommendation["profiles"]:
        lines.extend(
            [
                f"### {profile['label']}",
                "",
                f"- Backend: `{profile.get('backend')}`",
                f"- Measured: `{profile.get('measured')}`",
                f"- Reason: {profile.get('reason', '')}",
                "",
            ]
        )
        for warning in profile.get("warnings", []):
            lines.append(f"- Warning: {warning}")
        if profile.get("warnings"):
            lines.append("")
    lines.extend(["## Limitations", ""])
    for limitation in recommendation.get("limitations", []):
        lines.append(f"- {limitation}")
    return "\n".join(lines) + "\n"


def _reproducibility_document(
    channel_info: dict[str, Any],
    noise_info: dict[str, Any] | None,
    settings: dict[str, Any],
) -> dict[str, Any]:
    try:
        import scipy
        import h5py
        import matplotlib as mpl
        from importlib.metadata import version

        dependencies = {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "h5py": h5py.__version__,
            "matplotlib": mpl.__version__,
            "uwa-channels": version("uwa-channels"),
        }
    except Exception as exc:  # pragma: no cover - diagnostic fallback
        dependencies = {"collection_error": str(exc)}
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "command": " ".join(sys.argv),
        "working_directory": str(Path.cwd().resolve()),
        "inputs": {
            "channel": {
                "path": channel_info["path"],
                "size_bytes": channel_info["file_size_bytes"],
                "checksum_md5": channel_info["checksum_md5"],
            },
            "noise": (
                {
                    "path": noise_info["path"],
                    "size_bytes": noise_info["file_size_bytes"],
                    "checksum_md5": noise_info["checksum_md5"],
                }
                if noise_info else None
            ),
        },
        "settings": settings,
        "dependencies": dependencies,
        "random_seeds": {"bootstrap": 42, "noisegen": 42, "experiment_defaults": [42, 43, 44]},
        "data_version": {"zenodo_doi": ZENODO_DOI, "file_format_version": channel_info["version"]},
    }


def analyze_uwa_dataset(
    channel_path: str | Path,
    *,
    noise_path: str | Path | None = None,
    output_directory: str | Path = "results/parameter_analyzer",
    max_snapshots: int | None = None,
    noise_floor_policy: NoiseFloorPolicy | None = None,
    noise_sample_count: int = 1 << 16,
) -> dict[str, Any]:
    """Run the complete measured analysis and persist all requested artifacts."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    policy = noise_floor_policy or NoiseFloorPolicy()
    channel_info = inspect_channel(channel_path, checksum=True)
    noise_info = inspect_noise(noise_path, checksum=True) if noise_path else None
    arrays = load_channel_arrays(channel_path, max_snapshots=max_snapshots)
    if len(arrays.snapshot_indices) > 1:
        span = (arrays.snapshot_indices[-1] - arrays.snapshot_indices[0]) / arrays.fs_time_hz
        effective_fs_time = (len(arrays.snapshot_indices) - 1) / span if span > 0 else arrays.fs_time_hz
    else:
        effective_fs_time = arrays.fs_time_hz
    delay_result, delay_metrics = analyze_delay_domain(
        arrays.h,
        arrays.fs_delay_hz,
        effective_fs_time,
        policy,
    )
    doppler_result = analyze_doppler_domain(
        arrays.h,
        arrays.fs_time_hz,
        arrays.carrier_hz,
        snapshot_indices=arrays.snapshot_indices,
        tracking_name=arrays.tracking_name,
        tracking_phase_rad=arrays.tracking_phase_rad,
        tracking_sample_rate_hz=arrays.tracking_sample_rate_hz,
        f_resamp=arrays.f_resamp,
    )
    unpack_validation, unpacked_physical = _official_unpack_validation(
        channel_path,
        arrays.fs_delay_hz,
        arrays.fs_time_hz,
        policy,
        delay_metrics,
    )
    noise_result = analyze_noise_model(
        str(noise_path), sample_count=noise_sample_count, seed=42
    ) if noise_path else None

    nsd = arrays.metadata.get("nsd")
    if not isinstance(nsd, (int, float)) or nsd <= 0:
        nsd = 2.0
        symbol_origin = ValueOrigin.ESTIMATED.value
        symbol_note = "meta.nsd absent/unreadable; official released-file default Ns=2 used"
    else:
        symbol_origin = ValueOrigin.METADATA.value
        symbol_note = "derived as params.fs_delay/meta.nsd"
    derived_metadata = {
        "samples_per_symbol_delay_axis": nsd,
        "symbol_rate_symbols_per_s": arrays.fs_delay_hz / nsd,
        "symbol_rate_origin": symbol_origin,
        "symbol_rate_note": symbol_note,
    }

    records = parameter_records(channel_info, noise_info)
    records.extend(delay_parameter_records(delay_result, channel_info["path"]))
    records.extend(doppler_parameter_records(doppler_result, channel_info["path"]))
    if noise_result:
        # Replace duplicate metadata-only noise records with the richer records
        # only in downstream use; keeping both would make paper tables ambiguous.
        records = [
            record for record in records
            if record["parameter"] not in {"Noise Alpha", "Noise Beta", "Acoustic Bandwidth"}
        ]
        records.extend(noise_parameter_records(noise_result, noise_info["path"]))
    records.extend(
        [
            ParameterRecord(
                "Symbol Rate",
                derived_metadata["symbol_rate_symbols_per_s"],
                "symbols/s",
                ValueOrigin(derived_metadata["symbol_rate_origin"]),
                "medium" if symbol_origin == ValueOrigin.ESTIMATED.value else "high",
                channel_info["path"],
                derived_metadata["symbol_rate_note"],
            ).to_dict(),
            ParameterRecord(
                "Channel Uses",
                [1024, 2048, 4096],
                "complex symbols",
                ValueOrigin.ASSUMPTION,
                "high",
                "project initial experiment design",
                limitations="A transmission budget, not acoustic bandwidth in Hz.",
            ).to_dict(),
            ParameterRecord(
                "Packet Duration",
                {
                    str(k): k / derived_metadata["symbol_rate_symbols_per_s"]
                    for k in (1024, 2048, 4096)
                },
                "s without overhead",
                ValueOrigin.ESTIMATED,
                "medium",
                channel_info["path"],
                "T_packet=complex_channel_uses/symbol_rate",
                "Excludes pilots, guards, pulse shaping, synchronization and retransmission.",
            ).to_dict(),
            ParameterRecord(
                "Measured End-to-End Latency",
                None,
                "s",
                ValueOrigin.UNAVAILABLE,
                "high",
                channel_info["path"],
                limitations="A CIR recording does not contain application/modem end-to-end latency.",
            ).to_dict(),
            ParameterRecord(
                "Semantic Importance",
                None,
                "task-dependent",
                ValueOrigin.UNAVAILABLE,
                "high",
                "team-B interface",
                limitations="No semantic encoder/task head result was supplied.",
            ).to_dict(),
        ]
    )

    analysis = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "actual_measured_channel_analyzed": True,
        "synthetic": False,
        "channel": channel_info,
        "noise": noise_result,
        "derived_metadata": derived_metadata,
        "delay": delay_result,
        "doppler": doppler_result,
        "unpack_validation": unpack_validation,
        "parameter_records": records,
        "analysis_scope": {
            "snapshots_loaded": len(arrays.snapshot_indices),
            "snapshots_in_file": channel_info["snapshot_count"],
            "receivers": arrays.h.shape[1],
            "delay_taps": arrays.h.shape[2],
            "max_snapshots_setting": max_snapshots,
        },
        "truthfulness": {
            "snr_measured": False,
            "absolute_path_loss_measured": False,
            "end_to_end_latency_measured": False,
            "semantic_performance_measured": False,
            "noise_psd_is_raw_measurement": False,
        },
    }
    recommendation = build_recommendation(analysis)
    analysis["recommendation"] = recommendation

    _write_json(output / "channel_parameter_statistics.json", analysis)
    parameter_rows = []
    for record in records:
        parameter_rows.append(
            {
                "parameter": record["parameter"],
                "value_json": json.dumps(record["value"], ensure_ascii=False),
                "unit": record["unit"],
                "origin": record["origin"],
                "confidence": record["confidence"],
                "source": record["source"],
                "method": record["method"],
                "limitations": record["limitations"],
            }
        )
    _write_csv(output / "channel_parameter_statistics.csv", parameter_rows)
    _write_csv(
        output / "delay_snapshot_metrics.csv",
        _snapshot_rows(delay_metrics, arrays.fs_time_hz, arrays.snapshot_indices),
    )
    _write_json(output / "recommendation.json", recommendation)
    (output / "recommendation_report.md").write_text(
        _recommendation_markdown(recommendation), encoding="utf-8"
    )
    plan = build_experiment_plan(
        recommendation,
        config_directory=str((output / "configs").as_posix()),
    )
    export_plan_bundle(output / "configs", plan)
    settings = {
        "max_snapshots": max_snapshots,
        "noise_floor_policy": {
            "lower_quantile": policy.lower_quantile,
            "noise_margin_db": policy.noise_margin_db,
            "peak_relative_limit_db": policy.peak_relative_limit_db,
        },
        "noise_sample_count": noise_sample_count,
    }
    reproducibility = _reproducibility_document(channel_info, noise_info, settings)
    _write_json(output / "reproducibility_report.json", reproducibility)
    (output / "reproducibility_report.md").write_text(
        "# Reproducibility Report\n\n"
        f"- Channel: `{channel_info['path']}`\n"
        f"- Channel MD5: `{channel_info['checksum_md5']}`\n"
        f"- Noise: `{noise_info['path'] if noise_info else 'not supplied'}`\n"
        f"- Noise MD5: `{noise_info['checksum_md5'] if noise_info else 'n/a'}`\n"
        f"- Python: `{sys.version.split()[0]}`\n"
        f"- Snapshots analyzed: `{len(arrays.snapshot_indices)}`\n"
        "- Bootstrap seed: `42`\n"
        "- Noise realization seed: `42`\n\n"
        "See `reproducibility_report.json` for the complete machine-readable environment.\n",
        encoding="utf-8",
    )
    figures = _plot_delay_artifacts(
        arrays.h,
        arrays.fs_time_hz,
        arrays.snapshot_indices,
        delay_metrics,
        output,
    )
    figures.extend(_plot_doppler(doppler_result, output))
    figures.append(
        _plot_unpacked_cir(
            unpacked_physical,
            arrays.fs_time_hz,
            arrays.fs_delay_hz,
            output,
        )
    )
    if noise_result:
        figures.append(_plot_noise(noise_result, output))
    manifest = {
        "output_directory": str(output.resolve()),
        "statistics_json": "channel_parameter_statistics.json",
        "statistics_csv": "channel_parameter_statistics.csv",
        "delay_snapshot_csv": "delay_snapshot_metrics.csv",
        "recommendation_report": "recommendation_report.md",
        "experiment_configs": "configs/",
        "reproducibility_report": "reproducibility_report.md",
        "figures": figures,
    }
    _write_json(output / "artifact_manifest.json", manifest)
    analysis["artifact_manifest"] = manifest
    return jsonable(analysis)

