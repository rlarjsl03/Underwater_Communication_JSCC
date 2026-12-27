"""Train Semantic JSCC and pair it with the corresponding Stage 4 baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import _bootstrap  # noqa: F401
import torch

from data_adapters.subpipe_segmentation import json_file
from experiment.task_runs import (dataset, dataset_identity, digest, first_positive_batch, load_clean, read_yaml,
                                  resolve_profile, run_directory, runtime, write_yaml)
from src.channels.surrogate import PairedChannel
from src.models.task import build_jscc
from src.task_metrics import segmentation_loss


def stage5_config(stage4, stage5, seed):
    baseline = stage4 / f"seed{seed}"
    clean, image = baseline / "clean/best.pt", baseline / "image/best.pt"
    config = read_yaml(baseline / "image/config_resolved.yaml")
    recorded = config.pop("resolved_run")
    profile = resolve_profile(config["train_channel"])
    if (config["seed"] != seed or recorded["seed"] != seed or config["k"] != 1024
            or config["train_snr_db"] != 10 or config["test_snr_db"] != [0, 5, 10, 15, 20]
            or profile["kind"] != "awgn" or profile != recorded["channel"]
            or config.pop("validation_channel") != profile):
        raise ValueError(f"Stage 4 run {baseline} must use the common k=1024 AWGN protocol")
    if (Path(config["clean_checkpoint"]).resolve() != clean.resolve()
            or digest(clean) != recorded["clean_checkpoint_sha256"]
            or dataset_identity(config["dataset"]) != recorded["dataset"]):
        raise ValueError(f"Stage 4 parent model or dataset has changed: {baseline}")
    for weights in (clean, image):
        log = json.loads(weights.with_name("run.json").read_text(encoding="utf-8"))
        summary = json.loads(weights.with_name("training_summary.json").read_text(encoding="utf-8"))
        if log["exit_code"] != 0 or summary["checkpoint_sha256"] != digest(weights):
            raise ValueError(f"Stage 4 checkpoint failed integrity verification: {weights}")
    for field in ("device_used", "selection"):
        config.pop(field, None)
    config.update(output_root=stage5.as_posix(), clean_checkpoint=clean.as_posix(),
                  evaluation_output=(stage5 / "evaluation").as_posix(),
                  evaluation={"checkpoints": [
                      {"training": "awgn", "model": "image", "path": image.as_posix()},
                      {"training": "awgn", "model": "semantic", "path": (stage5 / "semantic/best.pt").as_posix()}],
                      "conditions": {"awgn": config["train_channel"]}})
    return config


def gradient_probe(config, device):
    """Exercise the real loss, channel and all four trainable stages on one training batch."""
    settings = config["dataset"]
    architecture = config["task_architecture"]
    clean = load_clean(config["clean_checkpoint"], dataset_identity(settings), device, architecture)
    model = build_jscc("semantic", config["k"], clean, architecture).to(device)
    batch = first_positive_batch(dataset(settings, "train"), config)
    image, mask = batch["image"].to(device), batch["mask"].to(device)
    channel = PairedChannel(resolve_profile(config["train_channel"])).to(device)
    noise_seed = int(config.get("validation_noise_seed", 3201))

    features = model.encoder(image)
    symbols = model.codec.encode(features)
    symbols.retain_grad()
    received = channel(symbols, snr_db=config["train_snr_db"], identifiers=batch["sample_id"], seed=noise_seed)
    recovered = model.codec.decode(received)
    logits = model.head(recovered)
    expected = (len(image), 64, 16, 16)
    if (features.shape != expected or recovered.shape != expected or not symbols.is_complex()
            or symbols.shape != (len(image), config["k"]) or received.shape != symbols.shape
            or logits.shape != (len(image), 2, 128, 128)):
        raise ValueError("The Semantic JSCC tensors differ from the agreed task interfaces")
    loss = segmentation_loss(logits, mask, foreground_weight=float(config.get("foreground_weight", 2.)))
    loss.backward()

    stages = {"semantic_encoder": model.encoder, "codec_analysis": model.codec.analysis,
              "codec_synthesis": model.codec.synthesis, "segmentation_head": model.head}
    gradients = {name: float(torch.stack([param.grad.detach().norm() for param in module.parameters()]).norm())
                 for name, module in stages.items()}
    gradients["transmit_symbols"] = float(symbols.grad.detach().norm())
    if not all(0. < value < float("inf") for value in gradients.values()):
        raise ValueError(f"A Semantic JSCC stage has a zero or nonfinite gradient: {gradients}")
    power = symbols.detach().abs().square().mean(1)
    noise_power = (received - symbols).detach().abs().square().mean(1)
    snr = 10 * (power / noise_power).log10()
    if not torch.allclose(power, torch.ones_like(power), atol=2e-6, rtol=0) or not torch.allclose(
            snr, snr.new_full(snr.shape, config["train_snr_db"]), atol=1e-4, rtol=0):
        raise ValueError("The training batch does not have unit transmit power and the configured SNR")
    return {"dataset_type": settings["type"], "training_seed": config["seed"], "sample_ids": batch["sample_id"],
            "noise_seed": noise_seed, "input_shape": list(image.shape), "feature_shape": list(features.shape),
            "complex_symbol_shape": list(symbols.shape), "received_feature_shape": list(recovered.shape),
            "logit_shape": list(logits.shape), "loss_ce_plus_dice": loss.detach().item(),
            "gradient_l2": gradients, "tx_power_per_frame": power.tolist(), "effective_snr_db_per_frame": snr.tolist()}


def run_seed(stage4, output, seed):
    path = output / f"seed{seed}"
    config = stage5_config(stage4, path, seed)
    device = runtime(config)
    with run_directory(path, device) as run:
        yaml_path = run / "awgn.yaml"
        write_yaml(yaml_path, config)
        json_file(run / "gradient_probe.json", gradient_probe(config, device))
        subprocess.run([sys.executable, "-u", "scripts/train_jscc.py", "--config", str(yaml_path), "--model", "semantic"],
                       check=True)
        subprocess.run([sys.executable, "-u", "scripts/evaluate.py", "--config", str(yaml_path)], check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage4", type=Path, default=Path("results/stage4"))
    cli.add_argument("--out", type=Path, default=Path("results/stage5"))
    cli.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = cli.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        cli.error("Training seeds must be distinct")
    for seed in args.seeds:
        run_seed(args.stage4, args.out, seed)


if __name__ == "__main__":
    main()
