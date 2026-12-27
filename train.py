"""Train the simplified image DeepJSCC baseline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import yaml

import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader, Subset

from src.channel import AcousticChannel, ChannelRuntimeConfig, MODE_ALIASES, canonical_mode
from src.data import ImageFiles, SyntheticImages
from src.experiment import (
    environment_metadata,
    plot_training_history,
    save_reconstruction_grid,
    seed_everything,
    seed_worker,
    write_csv,
    write_json,
)
from src.metrics import mse_per_image, psnr_per_image, ssim_per_image, summarize
from src.model import ConvDeepJSCC


BASELINE_LABEL = "Simplified DeepJSCC Baseline"


def _number_list(value, cast):
    if isinstance(value, (list, tuple)):
        return [cast(item) for item in value]
    return [cast(item.strip()) for item in str(value).split(",") if item.strip()]


def _config_defaults(argv: list[str] | None) -> tuple[dict[str, object], str | None]:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config")
    known, _ = pre_parser.parse_known_args(argv)
    if not known.config:
        return {}, None
    config_path = Path(known.config)
    try:
        raw = config_path.read_text(encoding="utf-8")
        payload = (
            yaml.safe_load(raw)
            if config_path.suffix.lower() in {".yaml", ".yml"}
            else json.loads(raw)
        )
    except FileNotFoundError as exc:
        raise SystemExit(f"config file not found: {config_path}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("training config must be a JSON object")
    return payload, str(config_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config_defaults, config_path = _config_defaults(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=config_path, help="Optional flat JSON or YAML config")
    parser.add_argument("--experiment-name", default="exp0_awgn")
    parser.add_argument("--data-root", default="data/SUIM/train_val/images")
    parser.add_argument("--splits", default="splits")
    parser.add_argument(
        "--synthetic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use procedural smoke-test images; never valid for paper results",
    )
    parser.add_argument("--synthetic-count", type=int, default=16)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--mode", choices=sorted(MODE_ALIASES), default="awgn")
    parser.add_argument("--snr", type=float, default=10.0)
    parser.add_argument("--speed", type=float, default=0.0)
    parser.add_argument("--k", type=int, choices=(1024, 2048, 4096), default=1024)
    parser.add_argument("--delays-ms", default="0,4,12")
    parser.add_argument("--amps", default="1,0.55,0.30")
    parser.add_argument("--symbol-rate", type=float, default=2000.0)
    parser.add_argument("--carrier-hz", type=float, default=12000.0)
    parser.add_argument("--sound-speed", type=float, default=1500.0)
    parser.add_argument("--channel-profile-name", default="initial_controlled_profile")
    parser.add_argument("--channel-parameter-origin", default="assumption")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-channel-seed", type=int, default=42000)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--reconstruction-count", type=int, default=4)
    parser.add_argument("--out", default="results/exp0_awgn")

    valid_destinations = {action.dest for action in parser._actions}
    unknown_keys = sorted(set(config_defaults) - valid_destinations)
    if unknown_keys:
        parser.error(f"unknown config keys: {', '.join(unknown_keys)}")
    parser.set_defaults(**config_defaults)
    args = parser.parse_args(argv)

    if not 0.0 < args.val_fraction < 0.5:
        parser.error("--val-fraction must be in (0, 0.5)")
    if args.epochs < 1 or args.batch < 1 or args.synthetic_count < 2:
        parser.error("epochs and batch must be positive; synthetic-count must be at least two")
    if args.max_images < 0 or args.num_workers < 0:
        parser.error("max-images and num-workers must be nonnegative")
    if args.reconstruction_count < 1:
        parser.error("reconstruction-count must be positive")
    return args


def _select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def _limit_indices(
    train_indices: list[int],
    validation_indices: list[int],
    maximum: int,
) -> tuple[list[int], list[int]]:
    total = len(train_indices) + len(validation_indices)
    if maximum <= 0 or maximum >= total:
        return train_indices, validation_indices
    if maximum < 2:
        raise ValueError("--max-images must be zero or at least two")
    validation_count = max(1, round(maximum * len(validation_indices) / total))
    validation_count = min(validation_count, len(validation_indices), maximum - 1)
    training_count = min(maximum - validation_count, len(train_indices))
    if training_count + validation_count < maximum:
        validation_count = min(maximum - training_count, len(validation_indices))
    return train_indices[:training_count], validation_indices[:validation_count]


def _prepare_data(args: argparse.Namespace):
    if args.synthetic:
        dataset = SyntheticImages(count=args.synthetic_count, seed=args.seed)
        identifiers = [f"synthetic_{index:05d}" for index in range(len(dataset))]
    else:
        dataset = ImageFiles(args.data_root)
        identifiers = [path.name for path in dataset.paths]

    split_generator = torch.Generator().manual_seed(args.seed)
    permutation = torch.randperm(len(dataset), generator=split_generator).tolist()
    validation_count = max(1, int(len(dataset) * args.val_fraction))
    fallback_validation = permutation[:validation_count]
    fallback_training = permutation[validation_count:]
    split_source = "deterministic_internal_split"

    if not args.synthetic and args.splits:
        split_directory = Path(args.splits)
        train_manifest = split_directory / "train.txt"
        validation_manifest = split_directory / "val.txt"
        if train_manifest.exists() != validation_manifest.exists():
            raise FileNotFoundError("both splits/train.txt and splits/val.txt are required")
        if train_manifest.exists():
            train_names = train_manifest.read_text(encoding="utf-8").splitlines()
            validation_names = validation_manifest.read_text(encoding="utf-8").splitlines()
            if len(train_names) != len(set(train_names)) or len(validation_names) != len(set(validation_names)):
                raise ValueError("split manifests must not contain duplicate image names")
            if set(train_names).intersection(validation_names):
                raise ValueError("train and validation manifests overlap")
            if set(train_names).union(validation_names) != set(identifiers):
                raise ValueError("split manifests must exactly cover the SUIM train_val images")
            index_by_name = {name: index for index, name in enumerate(identifiers)}
            fallback_training = [index_by_name[name] for name in train_names]
            fallback_validation = [index_by_name[name] for name in validation_names]
            split_source = str(split_directory.resolve())
        else:
            print(
                "WARNING: split manifests are absent; using and recording a deterministic fallback split."
            )

    training_indices, validation_indices = _limit_indices(
        fallback_training,
        fallback_validation,
        args.max_images,
    )
    if not training_indices or not validation_indices:
        raise ValueError("training and validation splits must both be non-empty")
    split_record = {
        "source": split_source,
        "seed": args.seed,
        "validation_fraction_requested": args.val_fraction,
        "max_images_debug_limit": args.max_images,
        "train_count": len(training_indices),
        "validation_count": len(validation_indices),
        "train_ids": [identifiers[index] for index in training_indices],
        "validation_ids": [identifiers[index] for index in validation_indices],
        "test_data_used": False,
    }
    return (
        Subset(dataset, training_indices),
        Subset(dataset, validation_indices),
        split_record,
    )


def _evaluate_validation(
    model: ConvDeepJSCC,
    channel: AcousticChannel,
    loader: DataLoader,
    runtime: ChannelRuntimeConfig,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    mse_values: list[float] = []
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    with torch.no_grad():
        for batch_index, images in enumerate(loader):
            images = images.to(device, non_blocking=True)
            batch_runtime = ChannelRuntimeConfig(
                snr_db=runtime.snr_db,
                mode=runtime.mode,
                speed_mps=runtime.speed_mps,
                realization_seed=int(runtime.realization_seed or 0) + batch_index,
            )
            reconstruction = model(images, channel, batch_runtime)
            mse_values.extend(mse_per_image(images, reconstruction).cpu().tolist())
            psnr_values.extend(psnr_per_image(images, reconstruction).cpu().tolist())
            ssim_values.extend(ssim_per_image(images, reconstruction).cpu().tolist())
    mse_mean, mse_std = summarize(mse_values)
    psnr_mean, psnr_std = summarize(psnr_values)
    ssim_mean, ssim_std = summarize(ssim_values)
    return {
        "val_mse": mse_mean,
        "val_mse_std": mse_std,
        "val_psnr_db": psnr_mean,
        "val_psnr_std_db": psnr_std,
        "val_ssim": ssim_mean,
        "val_ssim_std": ssim_std,
    }


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    start_time = time.perf_counter()
    seed_everything(args.seed, deterministic=args.deterministic)
    device = _select_device(args.device)
    output_directory = Path(args.out)
    output_directory.mkdir(parents=True, exist_ok=True)

    delays_ms = _number_list(args.delays_ms, float)
    amplitudes = _number_list(args.amps, float)
    channel = AcousticChannel(
        symbol_rate=args.symbol_rate,
        delays_ms=delays_ms,
        relative_amplitudes=amplitudes,
        carrier_hz=args.carrier_hz,
        sound_speed_mps=args.sound_speed,
    ).to(device)
    training_mode = canonical_mode(args.mode)
    runtime = ChannelRuntimeConfig(
        snr_db=args.snr,
        mode=training_mode,
        speed_mps=args.speed,
    )
    validation_runtime = ChannelRuntimeConfig(
        snr_db=args.snr,
        mode=training_mode,
        speed_mps=args.speed,
        realization_seed=args.val_channel_seed,
    )

    training_data, validation_data, split_record = _prepare_data(args)
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "batch_size": args.batch,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }
    training_loader = DataLoader(
        training_data,
        shuffle=True,
        generator=loader_generator,
        **loader_options,
    )
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)

    model = ConvDeepJSCC(args.k).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    resolved_config = {
        "experiment_name": args.experiment_name,
        "baseline_label": BASELINE_LABEL,
        "model": {
            "class": "ConvDeepJSCC",
            "image_resolution": [128, 128],
            "channel_uses_complex": args.k,
        },
        "data": {
            "dataset": "synthetic_smoke_only" if args.synthetic else "SUIM",
            "data_root": args.data_root,
            "synthetic": args.synthetic,
            "synthetic_results_must_not_be_reported": bool(args.synthetic),
            "split_record": "split_manifest.json",
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch,
            "optimizer": "Adam",
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "deterministic_algorithms": args.deterministic,
            "best_model_criterion": "minimum validation MSE",
            "validation_channel_seed": args.val_channel_seed,
            "device": str(device),
        },
        "channel": {
            **channel.describe(),
            "profile_name": args.channel_profile_name,
            "parameter_origin": args.channel_parameter_origin,
            "training_mode": training_mode,
            "training_snr_db": args.snr,
            "residual_speed_mps": args.speed,
        },
        "input_config": args.config,
        "command": " ".join(sys.argv),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_directory / "config.json", resolved_config)
    write_json(output_directory / "environment.json", environment_metadata())
    write_json(output_directory / "split_manifest.json", split_record)
    if args.synthetic:
        print("SYNTHETIC SMOKE TEST: outputs must not be used as research results.")

    history: list[dict[str, float | int]] = []
    best_validation_mse = float("inf")
    best_record: dict[str, float | int] | None = None
    checkpoint_path = output_directory / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        training_loss_sum = 0.0
        training_image_count = 0
        for images in training_loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(images, channel, runtime)
            loss = functional.mse_loss(reconstruction, images)
            loss.backward()
            optimizer.step()
            training_loss_sum += float(loss.item()) * images.shape[0]
            training_image_count += images.shape[0]

        validation_metrics = _evaluate_validation(
            model,
            channel,
            validation_loader,
            validation_runtime,
            device,
        )
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_mse": training_loss_sum / training_image_count,
            **validation_metrics,
        }
        history.append(row)
        write_csv(output_directory / "history.csv", history)
        print(
            f"epoch={epoch}/{args.epochs} train_mse={row['train_mse']:.6f} "
            f"val_mse={row['val_mse']:.6f} val_psnr={row['val_psnr_db']:.3f} "
            f"val_ssim={row['val_ssim']:.4f} device={device}"
        )

        if float(row["val_mse"]) < best_validation_mse:
            best_validation_mse = float(row["val_mse"])
            best_record = dict(row)
            checkpoint = {
                "format_version": 2,
                "baseline_label": BASELINE_LABEL,
                "state_dict": _cpu_state_dict(model),
                "model": {
                    "class": "ConvDeepJSCC",
                    "channel_uses": args.k,
                    "image_size": 128,
                },
                "training": resolved_config["training"],
                "data": resolved_config["data"],
                "channel": resolved_config["channel"],
                "best_validation": best_record,
                "synthetic": args.synthetic,
                "k": args.k,
                "mode": training_mode,
                "snr": args.snr,
                "seed": args.seed,
            }
            torch.save(checkpoint, checkpoint_path)

    if best_record is None:
        raise RuntimeError("training completed without a validation record")
    plot_training_history(history, output_directory / "loss_curve.png")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    sample_images = next(iter(validation_loader)).to(device)
    sample_runtime = ChannelRuntimeConfig(
        snr_db=args.snr,
        mode=training_mode,
        speed_mps=args.speed,
        realization_seed=args.val_channel_seed,
    )
    with torch.no_grad():
        sample_reconstruction = model(sample_images, channel, sample_runtime)
    save_reconstruction_grid(
        sample_images,
        sample_reconstruction,
        output_directory / "reconstruction_samples.png",
        synthetic=args.synthetic,
        maximum_images=args.reconstruction_count,
    )
    summary = {
        "status": "completed",
        "synthetic": args.synthetic,
        "paper_result_eligible": not args.synthetic,
        "best_checkpoint": str(checkpoint_path.resolve()),
        "best_validation": best_record,
        "duration_seconds": time.perf_counter() - start_time,
    }
    write_json(output_directory / "training_summary.json", summary)
    print(f"best checkpoint: {checkpoint_path}")
    print(f"artifacts: {output_directory}")


if __name__ == "__main__":
    main()
