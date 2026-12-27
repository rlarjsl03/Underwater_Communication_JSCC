"""Reproducible training and test loops for the SubPipe JSCC comparison."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

from data_adapters.subpipe_segmentation import SubPipeSegmentation, json_file, write_csv
from src.channels.surrogate import PairedChannel
from src.metrics import psnr_per_image, ssim_per_image
from src.models.task import CleanSegmentation, build_jscc
from src.task_metrics import confusion_matrix, iou_summary, segmentation_loss


def read_yaml(path):
    result = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected mapping in {path}")
    return result


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_yaml(path, config):
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def resolve_profile(reference):
    raw = read_yaml(reference["file"] if isinstance(reference, dict) else reference)
    return raw["profiles"][reference["key"]] if isinstance(reference, dict) else raw


def runtime(config):
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    requested = config.get("device", "auto")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but this PyTorch environment cannot use CUDA")
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return device


def environment(device):
    version = {}
    for key in ("torch", "numpy", "pillow", "scipy", "pyyaml", "h5py", "uwa-channels", "streamlit"):
        try:
            version[key] = importlib.metadata.version(key)
        except importlib.metadata.PackageNotFoundError:
            version[key] = None
    return {"python": platform.python_version(), "python_executable": sys.executable,
            "versions": version, "os": platform.platform(), "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(), "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_cpu_threads": torch.get_num_threads()}


@contextmanager
def run_directory(out, device):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    metadata = {"command": [sys.executable, *sys.argv], "start_utc": datetime.now(timezone.utc).isoformat(),
                "working_directory": str(Path.cwd()), "environment": environment(device), "status": "RUNNING"}
    json_file(out / "run.json", metadata)
    try:
        yield out
        metadata.update(status="DONE", exit_code=0)
    except BaseException as exc:
        metadata.update(status="FAILED", exit_code=1, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        metadata["end_utc"] = datetime.now(timezone.utc).isoformat()
        json_file(out / "run.json", metadata)


def dataset_identity(settings):
    dataset_type = settings.get("type", "LOCAL_SUBPIPE")
    audit_file = Path(settings["manifest"]).with_name("data_audit.json")
    split_hash, mapping_hash = digest(settings["manifest"]), digest(settings["label_mapping"])
    if audit_file.is_file():
        audited = json.loads(audit_file.read_text(encoding="utf-8"))
        if audited["type"] != dataset_type or audited["manifest_sha256"] != split_hash:
            raise ValueError("Dataset type or manifest differs from the data audit")
        if audited["split"]["status"] != "READY":
            raise ValueError("The audited dataset has no valid train/val/test split")
    elif dataset_type != "SYNTHETIC_TEST":
        raise FileNotFoundError(f"Missing dataset audit: {audit_file}")
    return {"type": dataset_type, "manifest_sha256": split_hash, "label_mapping_sha256": mapping_hash}


def dataset(settings, split):
    return SubPipeSegmentation(settings["root"], settings["manifest"], settings["label_mapping"], split,
                               augment=settings.get("augment", True))


def loader(data, config, split):
    return DataLoader(data, batch_size=int(config["batch_size"]), shuffle=split == "train",
                      generator=torch.Generator().manual_seed(int(config["seed"])),
                      num_workers=int(config.get("workers", 0)))


def _loss(model_kind, prediction, image, mask, config):
    if model_kind == "image":
        return F.mse_loss(prediction, image)
    return segmentation_loss(prediction, mask, foreground_weight=float(config.get("foreground_weight", 2.)))


def infer_batch(kind, model, task, image, channel, snr, identifiers, seed):
    if kind == "clean":
        return model(image), None, None
    symbols = model.encode(image)
    received = channel(symbols, snr_db=snr, identifiers=identifiers, seed=seed)
    decoded = model.decode(received)
    if kind == "image":
        return task(decoded) if task is not None else None, decoded, symbols
    return decoded, None, symbols


def train_epoch(kind, model, batches, optimizer, device, config, channel, seed):
    model.train()
    accumulated, count = 0., 0
    for batch in batches:
        image, mask = batch["image"].to(device), batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, reconstruction, _ = infer_batch(
            kind, model, None, image, channel, config.get("train_snr_db"), batch["sample_id"], seed)
        loss = _loss(kind, reconstruction if kind == "image" else logits, image, mask, config)
        loss.backward()
        optimizer.step()
        count += len(image)
        accumulated += loss.item() * len(image)
    return accumulated / count


@torch.inference_mode()
def score(kind, model, task, batches, device, config, *,
          channel=None, snr=None, noise_seed=0, per_frame=False, collect_reconstruction=False):
    model.eval()
    if task is not None:
        task.eval()
    matrix = torch.zeros(2, 2, dtype=torch.long)
    loss_sum, power_sum, seconds, count = 0., 0., 0., 0
    psnr, ssim, frames = [], [], []
    sample_reconstruction = None
    for batch in batches:
        image, mask = batch["image"].to(device), batch["mask"].to(device)
        sample_ids = batch["sample_id"]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        logits, reconstruction, symbols = infer_batch(kind, model, task, image, channel, snr, sample_ids, noise_seed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds += time.perf_counter() - start
        result = reconstruction if kind == "image" else logits
        loss_sum += _loss(kind, result, image, mask, config).item() * len(image)
        count += len(image)
        if symbols is not None:
            power_sum += symbols.abs().square().mean().item() * len(image)
        local_psnr, local_ssim = [None] * len(image), [None] * len(image)
        if reconstruction is not None:
            local_psnr = psnr_per_image(image, reconstruction).cpu().tolist()
            local_ssim = ssim_per_image(image, reconstruction).cpu().tolist()
            psnr.extend(local_psnr)
            ssim.extend(local_ssim)
            if collect_reconstruction and sample_reconstruction is None:
                sample_reconstruction = (image[:4].cpu(), reconstruction[:4].cpu(), list(sample_ids[:4]))
        if logits is None:
            continue
        pred = logits.argmax(1)
        if per_frame:
            for index, sample_id in enumerate(sample_ids):
                local = confusion_matrix(pred[index], mask[index]).cpu()
                matrix += local
                frames.append({"sample_id": sample_id, **iou_summary(local),
                               "intersection_pipeline": int(local[1, 1]),
                               "true_background": int(local[0, 0]), "false_pipeline": int(local[0, 1]),
                               "missed_pipeline": int(local[1, 0]),
                               "psnr_db": local_psnr[index], "ssim": local_ssim[index]})
        else:
            matrix += confusion_matrix(pred, mask).cpu()
    if not count:
        raise ValueError("cannot score an empty split")
    return {"images": count, "loss": loss_sum / count, **iou_summary(matrix),
            "psnr_db": float(np.mean(psnr)) if psnr else None, "ssim": float(np.mean(ssim)) if ssim else None,
            "mean_tx_power": power_sum / count if kind != "clean" else None,
            "forward_ms_per_image": 1000. * seconds / count}, frames, sample_reconstruction


def load_clean(path, identity, device, architecture=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["kind"] != "clean" or checkpoint["dataset"] != identity:
        raise ValueError("Clean checkpoint was trained on different dataset splits or label mapping")
    recorded = checkpoint.get("task_architecture", "plain_cnn")
    if architecture and architecture != recorded:
        raise ValueError("Clean checkpoint segmentation architecture differs from the configuration")
    model = CleanSegmentation(recorded)
    model.load_state_dict(checkpoint["model"])
    return model.to(device)


def _overfit(model, batch, config, device):
    settings = config.get("one_batch_overfit", {})
    steps = int(settings.get("steps", 0))
    if steps < 1:
        return None
    # Select the first training batch containing positive pixels.
    optimizer = torch.optim.Adam(model.parameters(), lr=float(settings.get("learning_rate", .003)))
    initial, _, _ = score("clean", model, None, [batch], device, config)
    for _ in range(steps):
        train_epoch("clean", model, [batch], optimizer, device, config, None, 0)
    final, _, _ = score("clean", model, None, [batch], device, config)
    threshold = float(settings.get("pipeline_iou_threshold", .80))
    return {"steps": steps, "initial": initial, "final": final, "target_pipeline_iou": threshold,
            "passed": final["pipeline_iou"] is not None and final["pipeline_iou"] >= threshold
            and final["loss"] < initial["loss"],
            "sample_ids": list(batch["sample_id"])}


def first_positive_batch(train_data, config):
    batch = next((item for item in loader(train_data, config, "train") if (item["mask"] == 1).any()), None)
    if batch is None:
        raise ValueError("no training batch with pipeline pixels")
    return batch


def diagnose_overfit(config, out):
    device = runtime(config)
    identity = dataset_identity(config["dataset"])
    model = CleanSegmentation(config.get("task_architecture", "unet")).to(device)
    batches = dataset(config["dataset"], "train")
    with run_directory(out, device) as out:
        write_yaml(out / "config_resolved.yaml", {**config, "dataset_identity": identity})
        result = _overfit(model, first_positive_batch(batches, config), config, device)
        if result is None:
            raise ValueError("diagnostic requires a positive number of optimizer steps")
        json_file(out / "one_batch_overfit.json", result)
        print(f"One-batch probe: IoU={result['final']['pipeline_iou']}, passed={result['passed']}", flush=True)
        if not result["passed"]:
            raise ValueError("configured one-batch threshold was not reached")


def train(config, kind, out):
    device = runtime(config)
    identity = dataset_identity(config["dataset"])
    architecture = config.get("task_architecture", "unet")
    clean = None if kind == "clean" else load_clean(config["clean_checkpoint"], identity, device, architecture)
    k = 0 if kind == "clean" else int(config["k"])
    model = (CleanSegmentation(architecture) if kind == "clean" else build_jscc(kind, k, clean, architecture)).to(device)
    if kind == "image":
        clean.eval().requires_grad_(False)
    train_profile = None if kind == "clean" else resolve_profile(config["train_channel"])
    val_profile = None if kind == "clean" else resolve_profile(config.get("val_channel", config["train_channel"]))
    training = None if train_profile is None else PairedChannel(train_profile).to(device)
    validation = None if val_profile is None else PairedChannel(val_profile).to(device)
    epochs = int(config["epochs"])
    if epochs < 1:
        raise ValueError("epochs must be positive")
    train_data = dataset(config["dataset"], "train")
    val_batches = loader(dataset(config["dataset"], "val"), config, "val")
    with run_directory(out, device) as out:
        checkpoint = {"kind": kind, "k": k, "dataset": identity, "seed": int(config["seed"]),
                      "task_architecture": architecture,
                      "train_snr_db": config.get("train_snr_db") if kind != "clean" else None,
                      "channel": train_profile, "clean_checkpoint_sha256": digest(config["clean_checkpoint"])
                      if clean is not None else None}
        write_yaml(out / "config_resolved.yaml", {**config, "resolved_run": checkpoint,
                                                 "validation_channel": val_profile,
                                                 "device_used": str(device),
                                                 "selection": "minimum validation MSE" if kind == "image"
                                                 else "maximum global validation pipeline IoU, then lower task loss"})
        if kind == "clean" and config.get("one_batch_overfit"):
            probe = _overfit(model, first_positive_batch(train_data, config), config, device)
            if probe is not None:
                json_file(out / "one_batch_overfit.json", probe)
                print(f"One-batch probe: IoU={probe['final']['pipeline_iou']}, passed={probe['passed']}", flush=True)
            runtime(config)
            model = CleanSegmentation(architecture).to(device)
        train_batches = loader(train_data, config, "train")
        # Match data augmentation draws across model variants independently of initialization.
        torch.manual_seed(int(config["seed"]) + 100)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=1e-4)
        history, best = [], None
        for epoch in range(1, epochs + 1):
            loss = train_epoch(kind, model, train_batches, optimizer, device, config,
                               training, int(config["seed"]) + 1000 * epoch)
            metrics, _, _ = score(kind, model, clean if kind == "image" else None, val_batches, device, config,
                                  channel=validation, snr=config.get("train_snr_db"),
                                  noise_seed=int(config.get("validation_noise_seed", 3201)))
            selection = (-metrics["loss"],) if kind == "image" else (
                metrics["pipeline_iou"] if metrics["pipeline_iou"] is not None else -1., -metrics["loss"])
            row = {"epoch": epoch, "train_loss": loss, **{f"val_{key}": value for key, value in metrics.items()}}
            history.append(row)
            if best is None or selection > best:
                best = selection
                temporary = out / "best.pt.tmp"
                torch.save({**checkpoint, "epoch": epoch, "model": model.state_dict()}, temporary)
                temporary.replace(out / "best.pt")
                json_file(out / "best_validation.json", row)
            write_csv(out / "history.csv", history)
            print(f"{kind} epoch {epoch:02d}/{epochs}: loss={loss:.4f} val_loss={metrics['loss']:.4f} "
                  f"val_pipe={metrics['pipeline_iou']}", flush=True)
        restored = torch.load(out / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(restored["model"])
        if kind == "clean":
            test, frames, _ = score(kind, model, None, loader(dataset(config["dataset"], "test"), config, "test"),
                                    device, config, per_frame=True)
            write_csv(out / "metrics.csv", [{"model": "clean", "dataset_type": identity["type"],
                                            "task_architecture": architecture,
                                            "train_seed": checkpoint["seed"], "k": 0, **test}])
            write_csv(out / "per_frame.csv", frames)
        json_file(out / "training_summary.json", {"checkpoint_sha256": digest(out / "best.pt"),
                                                 "best_epoch": restored["epoch"], "epochs_run": len(history),
                                                 "train_images": len(train_data), "val_images": len(val_batches.dataset)})
    return out
