"""Evaluate common SubPipe test images and paired channel draws."""

import argparse
from collections import defaultdict
import math
from pathlib import Path

import _bootstrap  # noqa: F401
from PIL import Image
import torch

from data_adapters.subpipe_segmentation import json_file, write_csv
from experiment.task_runs import (dataset, dataset_identity, digest, load_clean, loader, read_yaml,
                                  resolve_profile, run_directory, runtime, score, write_yaml)
from src.channels.surrogate import PairedChannel
from src.models.task import build_jscc


def _save_reconstruction(out, reconstruction):
    raw, decoded, ids = reconstruction
    tile = torch.cat((torch.cat(list(raw), dim=2), torch.cat(list(decoded), dim=2)), dim=1)
    Image.fromarray(tile.mul(255).round().byte().permute(1, 2, 0).numpy()).save(out)
    json_file(out.with_suffix(".json"), {"ordered_sample_ids": ids, "rows": ["original RGB", "reconstructed RGB"]})


def paired_checkpoints(settings, config, identity):
    sets = defaultdict(dict)
    parent_sha = digest(config["clean_checkpoint"])
    for entry in settings["checkpoints"]:
        kind = entry["model"]
        ckpt = torch.load(entry["path"], map_location="cpu", weights_only=True)
        if (ckpt["dataset"] != identity or ckpt["kind"] != kind or ckpt["k"] != config["k"]
                or ckpt.get("task_architecture", "plain_cnn") != config.get("task_architecture", "unet")
                or ckpt["clean_checkpoint_sha256"] != parent_sha or ckpt["train_snr_db"] != config["train_snr_db"]):
            raise ValueError(f"checkpoint dataset, clean model, k, or training SNR differs: {entry['path']}")
        partition = (entry["training"], ckpt["seed"])
        if kind in sets[partition]:
            raise ValueError(f"duplicate evaluation entry for {partition}/{kind}")
        sets[partition][kind] = (entry, ckpt)
    for partition, models in sets.items():
        if models.keys() != {"image", "semantic"}:
            raise ValueError(f"need both M1 and P for paired comparison in {partition}")
        if models["image"][1]["channel"] != models["semantic"][1]["channel"]:
            raise ValueError(f"M1 and P training channel configurations differ in {partition}")
    return sets


def evaluate(config, out):
    device = runtime(config)
    identity = dataset_identity(config["dataset"])
    test_data = dataset(config["dataset"], "test")
    test_batches = loader(test_data, config, "test")
    settings = config["evaluation"]
    architecture = config.get("task_architecture", "unet")
    clean = load_clean(config["clean_checkpoint"], identity, device, architecture)
    checkpoints = paired_checkpoints(settings, config, identity)
    conditions = {name: resolve_profile(spec) for name, spec in settings["conditions"].items()}
    test_snrs = list(map(float, config["test_snr_db"]))
    if not checkpoints or not conditions or not test_snrs or any(not math.isfinite(x) for x in test_snrs):
        raise ValueError("Specify checkpoint pairs, channels and finite SNRs")
    if len(test_snrs) != len(set(test_snrs)):
        raise ValueError("Test SNRs must be unique")
    for models in checkpoints.values():
        train_profile = models["image"][1]["channel"]
        if train_profile["kind"] == "measured_surrogate":
            lo_train, hi_train = train_profile["interval_s"]
            for name, profile in conditions.items():
                if (profile["kind"] == "measured_surrogate"
                        and profile["recording_sha256"] == train_profile["recording_sha256"]):
                    lo_eval, hi_eval = profile["interval_s"]
                    if min(hi_eval, hi_train) > max(lo_eval, lo_train):
                        raise ValueError(f"Train and test CIR intervals overlap for {name}")
    channels = {name: PairedChannel(profile).to(device) for name, profile in conditions.items()}
    noise_seed = int(config["evaluation_noise_seed"])
    rows, all_frames = [], []
    with run_directory(out, device) as out:
        write_yaml(out / "config_resolved.yaml", {**config, "test_identity": identity,
                                                 "resolved_channels": conditions, "device_used": str(device)})
        baseline, _, _ = score("clean", clean, None, test_batches, device, config)
        json_file(out / "clean_reference.json", baseline)
        for (training, train_seed), models in checkpoints.items():
            for kind, (entry, ckpt) in models.items():
                model = build_jscc(kind, ckpt["k"], None, architecture).to(device)
                model.load_state_dict(ckpt["model"])
                for condition, ch in channels.items():
                    for snr in test_snrs:
                        reconstruction = kind == "image" and condition == "awgn" and snr == 10
                        metrics, frames, preview = score(
                            kind, model, clean if kind == "image" else None, test_batches, device, config,
                            channel=ch, snr=snr, noise_seed=noise_seed, per_frame=True,
                            collect_reconstruction=reconstruction)
                        identifiers = {"dataset_type": identity["type"], "model": kind, "training": training,
                                       "task_architecture": architecture,
                                       "evaluation_channel": condition,
                                       "train_channel_scope": ckpt["channel"]["channel_scope"],
                                       "evaluation_channel_scope": ch.profile["channel_scope"],
                                       "channel_provenance": ch.profile["provenance"],
                                       "channel_window": ch.profile.get("window"),
                                       "k": ckpt["k"], "train_snr_db": ckpt["train_snr_db"],
                                       "test_snr_db": snr, "train_seed": train_seed, "noise_seed": noise_seed,
                                       "training_window": ckpt["channel"].get("window")}
                        rows.append({**identifiers, "best_epoch": ckpt["epoch"], "checkpoint": entry["path"],
                                     "test_manifest_sha256": identity["manifest_sha256"], **metrics})
                        all_frames.extend({**identifiers, **row} for row in frames)
                        if preview:
                            _save_reconstruction(out / f"reconstruction_{training}_{train_seed}_10dB.png", preview)
                        print(f"{training}/{kind} {condition} {snr:g} dB: IoU={metrics['pipeline_iou']:.5f}"
                              if metrics["pipeline_iou"] is not None else f"{training}/{kind} {condition}: IoU undefined",
                              flush=True)
        write_csv(out / "metrics.csv", rows)
        write_csv(out / "per_frame.csv", all_frames)
        json_file(out / "evaluation_summary.json", {
            "metrics_rows": len(rows), "per_frame_rows": len(all_frames),
            "test_sample_ids": [row["sample_id"] for row in test_data.rows],
            "identity": identity, "paired_noise_seed": noise_seed,
            "checkpoints": {entry["path"]: digest(entry["path"]) for entry in settings["checkpoints"]}})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True)
    cli.add_argument("--out", type=Path, help="Use a new evaluation directory")
    args = cli.parse_args()
    config = read_yaml(args.config)
    evaluate(config, args.out or config["evaluation_output"])


if __name__ == "__main__":
    main()
