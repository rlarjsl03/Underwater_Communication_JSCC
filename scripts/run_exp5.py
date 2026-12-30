"""EXP-5: adapt only the receiver segmenter of frozen image DeepJSCC.

Run from the repository root:
  .\.venv\Scripts\python.exe scripts/run_exp5.py --out results/exp5_adapted/run01

The original EXP-0..4 results and checkpoints are never modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data_adapters.subpipe_segmentation import write_csv
from experiment.task_runs import (
    dataset, dataset_identity, digest, infer_batch, load_clean, loader,
    read_yaml, resolve_profile, run_directory, runtime, score, write_yaml,
)
from src.channels.surrogate import PairedChannel
from src.models.task import build_jscc
from src.task_metrics import segmentation_loss

SEEDS = (42, 43, 44)
SNRS = (0., 5., 10., 15., 20.)
STAGES = ("stage5", "stage6")
K = 1024
TRAIN_SNR = 10.
VALIDATION_SEED = 3201
TEST_SEED = 29437


def csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def archived_metric(path: Path, training: str, model: str,
                    condition: str, seed: int, snr: float) -> dict:
    found = [
        row for row in csv_rows(path)
        if row["training"] == training and row["model"] == model
        and row["evaluation_channel"] == condition
        and int(row["train_seed"]) == seed and float(row["test_snr_db"]) == snr
    ]
    if len(found) != 1:
        raise RuntimeError(f"Expected one archived result in {path}: "
                           f"{training}/{model}/{condition}/{seed}/{snr}")
    return found[0]


def prepare_run(stage: str, seed: int):
    directory = Path(f"results/{stage}/seed{seed}/evaluation")
    config = read_yaml(directory / "config_resolved.yaml")
    archived = json.loads((directory / "evaluation_summary.json").read_text(encoding="utf-8"))
    identity = dataset_identity(config["dataset"])
    if (config["seed"] != seed or config["k"] != K
            or config["train_snr_db"] != TRAIN_SNR
            or config["validation_noise_seed"] != VALIDATION_SEED
            or config["evaluation_noise_seed"] != TEST_SEED
            or config["test_identity"] != identity):
        raise RuntimeError(f"Unexpected original protocol: {directory}")

    training = "awgn" if stage == "stage5" else "black_surrogate"
    original_image = [
        x for x in config["evaluation"]["checkpoints"]
        if x["training"] == training and x["model"] == "image"
    ]
    if len(original_image) != 1:
        raise RuntimeError("Missing unambiguous original image checkpoint")
    image_path = Path(original_image[0]["path"])
    if digest(image_path) != archived["checkpoints"][image_path.as_posix()]:
        raise RuntimeError(f"Image checkpoint modified: {image_path}")
    checkpoint = torch.load(image_path, map_location="cpu", weights_only=True)
    profile = resolve_profile(config["train_channel"])
    if (checkpoint["seed"] != seed or checkpoint["kind"] != "image"
            or checkpoint["k"] != K or checkpoint["channel"] != profile
            or checkpoint["dataset"] != identity):
        raise RuntimeError(f"Image checkpoint metadata does not match: {image_path}")

    clean_path = Path(config["clean_checkpoint"])
    if digest(clean_path) != checkpoint["clean_checkpoint_sha256"]:
        raise RuntimeError(f"Clean ancestor checkpoint modified: {clean_path}")
    if config.get("task_architecture") != "unet":
        raise RuntimeError("EXP-5 expects existing U-Net segmentation model")
    channels_to_test = ("awgn",) if stage == "stage5" else ("matched", "mismatch")
    return directory, config, identity, image_path, clean_path, channels_to_test


def make_models(config, identity, image_path, clean_path, device):
    image_checkpoint = torch.load(image_path, map_location="cpu", weights_only=True)
    image_jscc = build_jscc("image", K, None, "unet").to(device)
    image_jscc.load_state_dict(image_checkpoint["model"])
    image_jscc.eval().requires_grad_(False)
    original_seg = load_clean(clean_path, identity, device, "unet")
    original_seg.eval().requires_grad_(False)
    adapted_seg = load_clean(clean_path, identity, device, "unet")
    return image_jscc, original_seg, adapted_seg


def train_one_seed(stage, seed, output):
    source_dir, config, identity, image_path, clean_path, test_conditions = prepare_run(stage, seed)
    config = {**config, "device": "cpu"}  # match the archived CPU execution
    device = runtime(config)
    image_model, original_seg, adapted_seg = make_models(config, identity, image_path, clean_path, device)
    train_profile = resolve_profile(config["train_channel"])
    val_profile = resolve_profile(config.get("val_channel", config["train_channel"]))
    train_channel = PairedChannel(train_profile).to(device)
    val_channel = PairedChannel(val_profile).to(device)

    # Train and validation only. The held-out 24 test images are not accessed here.
    train_data = dataset(config["dataset"], "train")
    val_data = dataset(config["dataset"], "val")
    train_loader = loader(train_data, config, "train")
    val_loader = loader(val_data, config, "val")
    seed_dir = output / stage / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed + 100)
    optimizer = torch.optim.AdamW(adapted_seg.parameters(), lr=1e-4, weight_decay=1e-4)
    history = []
    best_score = (-math.inf, -math.inf)
    best_epoch = None
    best_path = seed_dir / "best.pt"

    for epoch in range(1, 25):
        adapted_seg.train()
        total_loss, total_count = 0., 0
        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["mask"].to(device)
            # Frozen JSCC: no gradient updates, only the receiver segmenter learns.
            with torch.no_grad():
                _, reconstruction, _ = infer_batch(
                    "image", image_model, None, images, train_channel,
                    TRAIN_SNR, batch["sample_id"], seed + 1000 * epoch
                )
            optimizer.zero_grad(set_to_none=True)
            logits = adapted_seg(reconstruction)
            loss = segmentation_loss(logits, targets, foreground_weight=2.)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(images)
            total_count += len(images)

        # Checkpoint is selected only with the validation set.
        adapted_seg.eval()
        val_metrics, _, _ = score(
            "image", image_model, adapted_seg, val_loader, device, config,
            channel=val_channel, snr=TRAIN_SNR, noise_seed=VALIDATION_SEED
        )
        value = val_metrics["pipeline_iou"]
        # In a validation IoU tie, prefer the earlier checkpoint.
        selection = (value if value is not None else -math.inf, -epoch)
        history.append({
            "stage": stage, "seed": seed, "epoch": epoch,
            "training_segmentation_loss": total_loss / total_count,
            "validation_pipeline_iou": value, "validation_miou": val_metrics["miou"]
        })
        if selection > best_score:
            best_score = selection
            best_epoch = epoch
            torch.save({
                "kind": "image_jscc_receiver_adaptation",
                "train_seed": seed, "best_epoch": epoch, "channel_uses": K,
                "train_snr_db": TRAIN_SNR,
                "image_checkpoint": image_path.as_posix(),
                "image_checkpoint_sha256": digest(image_path),
                "clean_checkpoint": clean_path.as_posix(),
                "clean_checkpoint_sha256": digest(clean_path),
                "dataset": identity,
                "model": adapted_seg.state_dict(),
                "val_pipeline_iou": value,
            }, best_path)
        print(f"{stage}/seed{seed} epoch {epoch:02d}/24 "
              f"train_loss={total_loss/total_count:.4f} val_pipe_iou={value:.4f}",
              flush=True)

    restored = torch.load(best_path, map_location="cpu", weights_only=True)
    if restored["image_checkpoint_sha256"] != digest(image_path):
        raise RuntimeError("Frozen JSCC provenance mismatch")
    adapted_seg.load_state_dict(restored["model"])
    adapted_seg.eval().requires_grad_(False)
    write_csv(seed_dir / "history.csv", history)

    test_data = dataset({**config["dataset"], "augment": False}, "test")
    if len(test_data) != 24:
        raise RuntimeError(f"Expected 24 held-out frames, got {len(test_data)}")
    test_loader = loader(test_data, config, "test")
    comparisons, all_frames = [], []

    for condition in test_conditions:
        profile = resolve_profile(config["evaluation"]["conditions"][condition])
        if profile != config["resolved_channels"][condition]:
            raise RuntimeError("Evaluation channel changed since original run")
        if profile["kind"] == "measured_surrogate":
            a, b = train_profile["interval_s"], profile["interval_s"]
            if (profile["recording_sha256"] != train_profile["recording_sha256"]
                    or min(a[1], b[1]) > max(a[0], b[0])):
                raise RuntimeError("Overlapping or mismatched measured channel intervals")
        channel = PairedChannel(profile).to(device)
        for snr in SNRS:
            adapted, frames, _ = score(
                "image", image_model, adapted_seg, test_loader, device, config,
                channel=channel, snr=snr, noise_seed=TEST_SEED, per_frame=True
            )
            orig = archived_metric(source_dir / "metrics.csv", "awgn" if stage == "stage5" else "black_surrogate",
                                   "image", condition, seed, snr)
            semantic = archived_metric(source_dir / "metrics.csv", "awgn" if stage == "stage5" else "black_surrogate",
                                       "semantic", condition, seed, snr)
            row = {
                "stage": stage, "seed": seed, "evaluation_channel": condition, "snr_db": snr,
                "k": K, "test_images": len(test_data), "best_epoch": best_epoch,
                "original_pipeline_iou": float(orig["pipeline_iou"]),
                "adapted_pipeline_iou": adapted["pipeline_iou"],
                "semantic_pipeline_iou": float(semantic["pipeline_iou"]),
                "improvement_over_original": adapted["pipeline_iou"] - float(orig["pipeline_iou"]),
                "semantic_minus_adapted": float(semantic["pipeline_iou"]) - adapted["pipeline_iou"],
                "original_miou": float(orig["miou"]),
                "adapted_miou": adapted["miou"],
                "semantic_miou": float(semantic["miou"]),
                "adapted_psnr_db": adapted["psnr_db"],
                "image_checkpoint_sha256": digest(image_path),
                "adapted_checkpoint_sha256": digest(best_path),
                "dataset_manifest_sha256": identity["manifest_sha256"],
                "evaluation_noise_seed": TEST_SEED
            }
            comparisons.append(row)
            all_frames.extend({
                "stage": stage, "seed": seed, "evaluation_channel": condition,
                "snr_db": snr, "k": K, **frame
            } for frame in frames)
    return comparisons, all_frames, history


def report(output, comparisons):
    write_csv(output / "comparison_by_seed.csv", comparisons)
    summary = []
    groups = sorted({(r["stage"], r["evaluation_channel"], r["snr_db"]) for r in comparisons})
    for stage, channel, snr in groups:
        subset = [r for r in comparisons
                  if (r["stage"], r["evaluation_channel"], r["snr_db"]) == (stage, channel, snr)]
        if sorted(r["seed"] for r in subset) != list(SEEDS):
            raise RuntimeError(f"Missing seed at {stage}/{channel}/{snr}")
        row = {"stage": stage, "evaluation_channel": channel, "snr_db": snr, "seed_count": 3}
        for field in ("original_pipeline_iou", "adapted_pipeline_iou",
                      "semantic_pipeline_iou", "improvement_over_original", "semantic_minus_adapted",
                      "original_miou", "adapted_miou", "semantic_miou"):
            values = [float(r[field]) for r in subset]
            row[field + "_mean"] = mean(values)
            row[field + "_std"] = stdev(values)
        summary.append(row)
    write_csv(output / "comparison_seed_summary.csv", summary)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    choices = (("stage5", "awgn", "AWGN"), ("stage6", "matched", "Black nominal"),
               ("stage6", "mismatch", "Black late"))
    for ax, (stage, channel, title) in zip(axes, choices):
        sub = [x for x in summary if x["stage"] == stage and x["evaluation_channel"] == channel]
        sub.sort(key=lambda r: float(r["snr_db"]))
        if not sub:
            continue
        for field, label in (("original_pipeline_iou", "M1 Original"),
                             ("adapted_pipeline_iou", "M1 Adapted"),
                             ("semantic_pipeline_iou", "Semantic JSCC")):
            ax.errorbar([r["snr_db"] for r in sub],
                        [r[field + "_mean"] for r in sub],
                        yerr=[r[field + "_std"] for r in sub],
                        marker="o", label=label)
        ax.set(title=title, xlabel="Receive SNR (dB)", ylabel="Pipeline IoU", ylim=(0, 1))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "iou_comparison.png", dpi=180)
    fig.savefig(output / "iou_comparison.pdf")
    plt.close(fig)

    lines = [
        "# EXP-5 · 복원 영상에 적응한 Image DeepJSCC 수신 분할기",
        "",
        "기존 M1 Image DeepJSCC 가중치를 동결하고 같은 seed의 M0 분할기만 복원 RGB로 미세조정했다.",
        "검증 Pipeline IoU로 최적 epoch를 선택했으며, 24장의 홀드아웃 시험 영상은 모델 선택에 사용하지 않았다.",
        "Seed 42·43·44, k=1024, 학습 SNR 10 dB, 24 epochs, AdamW LR=1e-4.",
        "평가 시 AWGN, Black nominal, Black late를 기존 archive의 동일 시험 조건과 잡음 Seed 29437로 비교했다.",
        "",
        "| 평가 채널 | 수신 SNR | 기존 M1 IoU | 적응 M1 IoU | Semantic JSCC IoU |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        if row["snr_db"] == 10.:
            lines.append(
                f"| {row['evaluation_channel']} | 10 dB | "
                f"{row['original_pipeline_iou_mean']:.4f} ± {row['original_pipeline_iou_std']:.4f} | "
                f"{row['adapted_pipeline_iou_mean']:.4f} ± {row['adapted_pipeline_iou_std']:.4f} | "
                f"{row['semantic_pipeline_iou_mean']:.4f} ± {row['semantic_pipeline_iou_std']:.4f} |"
            )
    lines += [
        "",
        "## 해석 제한",
        "- M1-Adapted와 기존 M1의 차이는 수신 분할기 적응 효과를 격리한다.",
        "- M1-Adapted와 Semantic JSCC는 구조와 학습 목적이 다르므로 Encoder 단독의 인과 효과를 주장하지 않는다.",
        "- 같은 운항의 24장과 한 Black 채널의 분리된 창만 사용한 탐색적 비교다.",
        "- Black은 실측 CIR에서 파생한 기저대역 surrogate이며 실해역 종단 간 모뎀 검증이 아니다.",
        "- 실험 중 수온·염분·실측 NTU 값을 신경망 채널 입력으로 사용하지 않았다.",
        "",
        "## 출처",
        "기존 M1 및 Semantic JSCC 원수치는 stage5/stage6 seed별 evaluation/metrics.csv에서 읽었다.",
        "적응 모델의 가중치와 24-epoch 학습 로그는 이 결과 폴더 하위의 stage별 seed 폴더에 있다.",
    ]
    (output / "EXP5_REPORT_KO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/exp5_adapted/run01"))
    args = p.parse_args()
    config = read_yaml(Path("results/stage5/seed42/evaluation/config_resolved.yaml"))
    device = runtime({**config, "device": "cpu"})
    with run_directory(args.out, device) as output:
        write_yaml(output / "exp5_protocol.yaml", {
            "objective": "adapt receiver segmentation only; Image JSCC remains frozen",
            "stages": list(STAGES), "seeds": list(SEEDS), "k": K,
            "train_snr_db": TRAIN_SNR, "test_snr_db": list(SNRS),
            "validation_noise_seed": VALIDATION_SEED, "evaluation_noise_seed": TEST_SEED,
            "epochs": 24, "batch_size": 8, "learning_rate": 1e-4,
            "weight_decay": 1e-4, "checkpoint_selection": "maximum validation Pipeline IoU",
            "device": "cpu",
        })
        comparisons, all_frames, histories = [], [], []
        for stage in STAGES:
            for seed in SEEDS:
                new_rows, new_frames, history = train_one_seed(stage, seed, output)
                comparisons.extend(new_rows)
                all_frames.extend(new_frames)
                histories.extend(history)
        write_csv(output / "training_history.csv", histories)
        write_csv(output / "adapted_per_frame.csv", all_frames)
        report(output, comparisons)
        print(f"EXP-5 complete: {len(comparisons)} seed/channel/SNR comparisons in {output}", flush=True)


if __name__ == "__main__":
    main()
