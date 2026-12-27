"""Evaluate one or more DeepJSCC checkpoints on shared channel realizations."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from src.channel import AcousticChannel, ChannelRuntimeConfig, MODE_ALIASES, canonical_mode
from src.data import ImageFiles, SyntheticImages
from src.experiment import environment_metadata, seed_everything, seed_worker, write_csv, write_json
from src.metrics import mse_per_image, psnr_per_image, ssim_per_image, summarize
from src.model import ConvDeepJSCC


def _number_list(value, cast):
    if isinstance(value, (list, tuple)):
        return [cast(item) for item in value]
    return [cast(item.strip()) for item in str(value).split(",") if item.strip()]


def _checkpoint_spec(value: str) -> tuple[str, str, Path]:
    if "=" in value:
        name, raw_path = value.split("=", 1)
        if not name.strip():
            raise argparse.ArgumentTypeError("checkpoint name cannot be empty")
        name = name.strip()
        family = name.split("@", 1)[0]
        return name, family, Path(raw_path)
    path = Path(value)
    name = path.parent.name or path.stem
    return name, name, path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="Checkpoint path or NAME=PATH; repeat for model comparisons",
    )
    parser.add_argument("--test-root", default="data/SUIM/TEST/images")
    parser.add_argument(
        "--synthetic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Smoke test only; synthetic metrics are marked in every artifact",
    )
    parser.add_argument("--synthetic-count", type=int, default=8)
    parser.add_argument("--snrs", default="0,5,10,15,20")
    parser.add_argument("--profiles", help="JSON or YAML channel profile file")
    parser.add_argument(
        "--modes",
        default="awgn,fixed_multipath,random_phase_multipath,residual_doppler",
        help="Fallback modes when --profiles is omitted",
    )
    parser.add_argument("--delays-ms", default="0,4,12")
    parser.add_argument("--amps", default="1,0.55,0.30")
    parser.add_argument("--symbol-rate", type=float, default=2000.0)
    parser.add_argument("--carrier-hz", type=float, default=12000.0)
    parser.add_argument("--sound-speed", type=float, default=1500.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--strict-comparability",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require matched architecture/training settings for multiple checkpoints",
    )
    parser.add_argument("--plot-kind", choices=("generic", "exp1", "exp2"), default="generic")
    parser.add_argument("--out-dir", default="results/evaluation")
    args = parser.parse_args(argv)
    if args.synthetic_count < 1 or args.batch < 1:
        parser.error("synthetic-count and batch must be positive")
    if args.max_images < 0 or args.num_workers < 0:
        parser.error("max-images and num-workers must be nonnegative")
    return args


def _select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def _load_profiles(args: argparse.Namespace) -> tuple[list[dict[str, object]], dict[str, object]]:
    if args.profiles:
        source_path = Path(args.profiles)
        try:
            raw = source_path.read_text(encoding="utf-8")
            payload = (
                yaml.safe_load(raw)
                if source_path.suffix.lower() in {".yaml", ".yml"}
                else json.loads(raw)
            )
        except FileNotFoundError as exc:
            raise SystemExit(f"channel profile file not found: {source_path}") from exc
        raw_profiles = payload.get("profiles") if isinstance(payload, dict) else None
        if not isinstance(raw_profiles, list):
            raise SystemExit("channel profile JSON/YAML must contain a profiles list")
        profile_document = dict(payload)
        profile_document["source"] = str(source_path.resolve())
    else:
        raw_profiles = [
            {
                "name": canonical_mode(mode.strip()),
                "mode": canonical_mode(mode.strip()),
            }
            for mode in args.modes.split(",")
            if mode.strip()
        ]
        profile_document = {
            "notes": ["Generated from evaluate.py command-line defaults."],
            "profiles": raw_profiles,
            "source": "command_line",
        }

    defaults = {
        "delays_ms": _number_list(args.delays_ms, float),
        "relative_amplitudes": _number_list(args.amps, float),
        "symbol_rate": args.symbol_rate,
        "carrier_hz": args.carrier_hz,
        "sound_speed_mps": args.sound_speed,
        "speed_mps": args.speed,
    }
    profiles: list[dict[str, object]] = []
    names: set[str] = set()
    for index, raw_profile in enumerate(raw_profiles):
        if not isinstance(raw_profile, dict):
            raise SystemExit(f"profile {index} must be a mapping")
        profile = {**defaults, **raw_profile}
        profile["mode"] = canonical_mode(str(profile.get("mode", "")))
        profile["name"] = str(profile.get("name") or profile["mode"])
        if profile["name"] in names:
            raise SystemExit(f"duplicate channel profile name: {profile['name']}")
        names.add(str(profile["name"]))
        profile["delays_ms"] = _number_list(profile["delays_ms"], float)
        profile["relative_amplitudes"] = _number_list(profile["relative_amplitudes"], float)
        profiles.append(profile)
    if not profiles:
        raise SystemExit("at least one channel profile is required")
    profile_document["resolved_profiles"] = profiles
    return profiles, profile_document


def _checkpoint_channel_uses(checkpoint: dict[str, object]) -> int:
    model_metadata = checkpoint.get("model", {})
    if isinstance(model_metadata, dict) and "channel_uses" in model_metadata:
        return int(model_metadata["channel_uses"])
    return int(checkpoint["k"])


def _load_models(
    checkpoint_arguments: list[str],
    device: torch.device,
    synthetic_evaluation: bool,
) -> list[dict[str, object]]:
    models: list[dict[str, object]] = []
    names: set[str] = set()
    for argument in checkpoint_arguments:
        name, family, checkpoint_path = _checkpoint_spec(argument)
        if name in names:
            raise SystemExit(f"duplicate model name: {name}")
        names.add(name)
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except FileNotFoundError as exc:
            raise SystemExit(f"checkpoint not found: {checkpoint_path}") from exc
        checkpoint_is_synthetic = bool(checkpoint.get("synthetic", False))
        if checkpoint_is_synthetic and not synthetic_evaluation:
            raise SystemExit(
                f"{checkpoint_path} was trained on synthetic data; pass --synthetic only for a smoke test"
            )
        channel_uses = _checkpoint_channel_uses(checkpoint)
        model = ConvDeepJSCC(channel_uses).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        models.append(
            {
                "name": name,
                "family": family,
                "path": checkpoint_path.resolve(),
                "checkpoint": checkpoint,
                "model": model,
                "channel_uses": channel_uses,
            }
        )
    return models


def _validate_comparability(models: list[dict[str, object]], strict: bool) -> None:
    channel_uses = {int(item["channel_uses"]) for item in models}
    if len(channel_uses) != 1:
        raise SystemExit("all compared models must use the same number of complex channel uses")
    if len(models) < 2 or not strict:
        return
    comparable_fields = (
        "epochs",
        "batch_size",
        "optimizer",
        "learning_rate",
        "weight_decay",
        "seed",
    )
    reference_checkpoint = models[0]["checkpoint"]
    reference_training = reference_checkpoint.get("training", {})
    if not isinstance(reference_training, dict):
        raise SystemExit("strict comparison requires version-2 checkpoints with training metadata")
    for item in models[1:]:
        training = item["checkpoint"].get("training", {})
        if not isinstance(training, dict):
            raise SystemExit("strict comparison requires version-2 checkpoints with training metadata")
        mismatches = [
            field
            for field in comparable_fields
            if reference_training.get(field) != training.get(field)
        ]
        if mismatches:
            raise SystemExit(
                f"checkpoint {item['name']} is not comparable to {models[0]['name']}; "
                f"different fields: {', '.join(mismatches)}"
            )


def _training_value(checkpoint: dict[str, object], field: str, legacy_field: str):
    channel_metadata = checkpoint.get("channel", {})
    if isinstance(channel_metadata, dict) and field in channel_metadata:
        return channel_metadata[field]
    return checkpoint.get(legacy_field)


def _plot_lines(
    rows: list[dict[str, object]],
    metric: str,
    ylabel: str,
    destination: Path,
    synthetic: bool,
) -> None:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["eval_profile"]))].append(row)
    figure, axis = plt.subplots(figsize=(8.5, 5.5))
    for (model_name, profile_name), group_rows in sorted(grouped.items()):
        ordered = sorted(group_rows, key=lambda row: float(row["snr_db"]))
        axis.plot(
            [float(row["snr_db"]) for row in ordered],
            [float(row[metric]) for row in ordered],
            marker="o",
            label=f"{model_name} | {profile_name}",
        )
    axis.set_xlabel("SNR (dB)")
    axis.set_ylabel(ylabel)
    title = "Channel Evaluation"
    if synthetic:
        title += " — SYNTHETIC SMOKE TEST (NOT FOR PAPER)"
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def _plot_mismatch(
    rows: list[dict[str, object]],
    destination: Path,
    synthetic: bool,
) -> None:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["eval_profile"]))].append(row)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for (model_name, profile_name), group_rows in sorted(grouped.items()):
        ordered = sorted(group_rows, key=lambda row: float(row["snr_db"]))
        snrs = [float(row["snr_db"]) for row in ordered]
        label = f"{model_name} | {profile_name}"
        axes[0].plot(snrs, [float(row["psnr_mean_db"]) for row in ordered], marker="o", label=label)
        axes[1].plot(snrs, [float(row["ssim_mean"]) for row in ordered], marker="o", label=label)
    axes[0].set_ylabel("PSNR (dB)")
    axes[1].set_ylabel("SSIM")
    for axis in axes:
        axis.set_xlabel("SNR (dB)")
        axis.grid(True, alpha=0.3)
    title = "Training/Test Channel Mismatch"
    if synthetic:
        title += " — SYNTHETIC SMOKE TEST (NOT FOR PAPER)"
    figure.suptitle(title)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    figure.tight_layout(rect=(0, 0.13, 1, 0.94))
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed, deterministic=True)
    device = _select_device(args.device)
    output_directory = Path(args.out_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    snrs = _number_list(args.snrs, float)
    if not snrs:
        raise SystemExit("at least one SNR is required")
    profiles, profile_document = _load_profiles(args)
    models = _load_models(args.checkpoint, device, args.synthetic)
    _validate_comparability(models, args.strict_comparability)

    dataset = (
        SyntheticImages(count=args.synthetic_count, seed=args.seed + 1)
        if args.synthetic
        else ImageFiles(args.test_root)
    )
    if args.max_images:
        dataset = Subset(dataset, range(min(len(dataset), args.max_images)))
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )

    rows: list[dict[str, object]] = []
    resolved_profiles: list[dict[str, object]] = []
    for profile_index, profile in enumerate(profiles):
        channel = AcousticChannel(
            symbol_rate=float(profile["symbol_rate"]),
            delays_ms=_number_list(profile["delays_ms"], float),
            relative_amplitudes=_number_list(profile["relative_amplitudes"], float),
            carrier_hz=float(profile["carrier_hz"]),
            sound_speed_mps=float(profile["sound_speed_mps"]),
        ).to(device)
        resolved_profile = {**profile, "resolved_channel": channel.describe()}
        resolved_profiles.append(resolved_profile)

        for snr_index, snr_db in enumerate(snrs):
            accumulators = {
                str(item["name"]): {"mse": [], "psnr": [], "ssim": []}
                for item in models
            }
            for batch_index, images in enumerate(loader):
                images = images.to(device, non_blocking=True)
                realization_seed = (
                    args.seed
                    + profile_index * 1_000_000
                    + snr_index * 10_000
                    + batch_index
                )
                runtime = ChannelRuntimeConfig(
                    snr_db=snr_db,
                    mode=str(profile["mode"]),
                    speed_mps=float(profile["speed_mps"]),
                    realization_seed=realization_seed,
                )
                with torch.no_grad():
                    for item in models:
                        reconstruction = item["model"](images, channel, runtime)
                        bucket = accumulators[str(item["name"])]
                        bucket["mse"].extend(mse_per_image(images, reconstruction).cpu().tolist())
                        bucket["psnr"].extend(psnr_per_image(images, reconstruction).cpu().tolist())
                        bucket["ssim"].extend(ssim_per_image(images, reconstruction).cpu().tolist())

            for item in models:
                checkpoint = item["checkpoint"]
                bucket = accumulators[str(item["name"])]
                mse_mean, mse_std = summarize(bucket["mse"])
                psnr_mean, psnr_std = summarize(bucket["psnr"])
                ssim_mean, ssim_std = summarize(bucket["ssim"])
                rows.append(
                    {
                        "model": item["name"],
                        "model_family": item["family"],
                        "checkpoint": str(item["path"]),
                        "baseline_label": checkpoint.get("baseline_label", "Simplified DeepJSCC Baseline"),
                        "train_channel": _training_value(checkpoint, "training_mode", "mode"),
                        "train_channel_profile": checkpoint.get("channel", {}).get("profile_name"),
                        "train_channel_parameter_origin": checkpoint.get("channel", {}).get(
                            "parameter_origin", "legacy_unspecified"
                        ),
                        "train_snr_db": _training_value(checkpoint, "training_snr_db", "snr"),
                        "training_seed": checkpoint.get("seed", checkpoint.get("training", {}).get("seed")),
                        "eval_profile": profile["name"],
                        "eval_profile_parameter_origin": profile.get(
                            "parameter_origin", "assumption"
                        ),
                        "eval_mode": profile["mode"],
                        "snr_db": snr_db,
                        "speed_mps": profile["speed_mps"],
                        "channel_uses": item["channel_uses"],
                        "evaluation_seed": args.seed,
                        "shared_realization_policy": "same profile/SNR/batch seed for every model",
                        "num_images": len(bucket["mse"]),
                        "synthetic": args.synthetic,
                        "paper_result_eligible": not args.synthetic,
                        "delay_ms": json.dumps(profile["delays_ms"]),
                        "delay_symbols": json.dumps(channel.describe()["delay_symbols"]),
                        "relative_path_amplitudes": json.dumps(profile["relative_amplitudes"]),
                        "symbol_rate": profile["symbol_rate"],
                        "carrier_hz": profile["carrier_hz"],
                        "mse_mean": mse_mean,
                        "mse_std": mse_std,
                        "psnr_mean_db": psnr_mean,
                        "psnr_std_db": psnr_std,
                        "ssim_mean": ssim_mean,
                        "ssim_std": ssim_std,
                    }
                )
                print(
                    f"model={item['name']} profile={profile['name']} snr={snr_db:g} "
                    f"psnr={psnr_mean:.3f} ssim={ssim_mean:.4f} n={len(bucket['mse'])}"
                )

    write_csv(output_directory / "metrics.csv", rows)
    profile_document["resolved_profiles"] = resolved_profiles
    profile_document.setdefault("initial_values_are_measured", False)
    profile_document["exact_measured_replay"] = False
    write_json(output_directory / "channel_profiles.json", profile_document)
    write_json(output_directory / "environment.json", environment_metadata())
    write_json(
        output_directory / "evaluation_config.json",
        {
            "command": " ".join(sys.argv),
            "device": str(device),
            "test_dataset": "synthetic_smoke_only" if args.synthetic else "SUIM official test images",
            "test_root": args.test_root,
            "snrs_db": snrs,
            "evaluation_seed": args.seed,
            "strict_comparability": args.strict_comparability,
            "checkpoint_paths": [str(item["path"]) for item in models],
            "synthetic": args.synthetic,
            "paper_result_eligible": not args.synthetic,
        },
    )

    if args.plot_kind == "exp2":
        _plot_mismatch(rows, output_directory / "mismatch_comparison.png", args.synthetic)
    else:
        _plot_lines(
            rows,
            "psnr_mean_db",
            "PSNR (dB)",
            output_directory / "psnr_vs_snr.png",
            args.synthetic,
        )
        _plot_lines(
            rows,
            "ssim_mean",
            "SSIM",
            output_directory / "ssim_vs_snr.png",
            args.synthetic,
        )
    print(f"evaluation artifacts: {output_directory}")


if __name__ == "__main__":
    main()
