"""Verify the manuscript's evidence and index the audited artifacts for handoff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from analysis.task_results import manuscript_observations
from data_adapters.subpipe_segmentation import json_file, write_csv
from data_adapters.uwa_channels import file_digest
from experiment.task_runs import run_directory
from summarize_stage5 import read_csv, read_json


def verify_comparisons(root):
    audit = root / "data_audit/stage2"
    clean, awgn, acoustic = (read_json(root / sub / "evaluation_summary.json") for sub in
                             ("stage4/evaluation", "stage5/comparison", "stage6/comparison"))
    identity = clean["dataset"]
    manifest = audit / "split_manifest.csv"
    label_mapping = audit / "label_mapping.json"
    split = read_json(audit / "data_audit.json")
    test_ids = [row["sample_id"] for row in read_csv(manifest) if row["split"] == "test"]
    if (identity != awgn["dataset"] or identity != acoustic["dataset"] or identity["type"] == "SYNTHETIC_TEST"
            or split["split"]["status"] != "READY" or split["type"] != identity["type"]
            or file_digest(manifest, "sha256") != identity["manifest_sha256"]
            or file_digest(label_mapping, "sha256") != identity["label_mapping_sha256"]
            or not test_ids or any(record["test_sample_ids"] != test_ids for record in (clean, awgn, acoustic))):
        raise ValueError("The dataset hashes or ordered test frames differ across the audited experiments")

    fields = ("k", "train_snr_db", "test_snrs_db", "training_seeds", "evaluation_noise_seed")
    if any(awgn[field] != acoustic[field] for field in fields):
        raise ValueError("The AWGN and Black studies use different symbol budgets, SNRs or seeds")
    awgn_rows = manuscript_observations(root, "exp1")
    acoustic_rows = manuscript_observations(root, "exp2")
    primary = [row for row in awgn_rows if row["k"] == awgn["k"]]
    awgn_controls = [row for row in acoustic_rows if row["training"] == row["evaluation_channel"] == "awgn"]
    estimates = ("pipeline_iou", "miou", "psnr_db", "ssim")

    def scores(rows):
        return {(row["model"], row["train_seed"], row["test_snr_db"]): tuple(row[field] for field in estimates)
                for row in rows}

    if (len(primary) + len(awgn["training_seeds"]) != awgn["metrics_rows"]
            or len(acoustic_rows) != acoustic["metrics_rows"] or len(primary) != len(awgn_controls)
            or len(scores(primary)) != len(primary) or scores(primary) != scores(awgn_controls)
            or any(row["test_manifest_sha256"] != identity["manifest_sha256"] for row in awgn_rows + acoustic_rows)):
        raise ValueError("The manuscript tables differ from the reviewed metrics or the Stage 6 AWGN controls")
    return clean, awgn, acoustic, split, len(awgn_rows) - len(primary)


def verify_checkpoints(root, awgn, acoustic):
    by_path = {}
    for row in read_csv(root / "stage4/evaluation/checkpoint_validation.csv"):
        by_path[Path(row["path"])] = row["checkpoint_sha256"]
    for seed in awgn["training_seeds"]:
        for filename, sha in awgn["checks_by_seed"][str(seed)]["checkpoint_sha256"].items():
            path = Path(filename)
            if path in by_path and by_path[path] != sha:
                raise ValueError(f"The Stage 4 and Stage 5 checkpoint hashes differ: {path}")
            by_path[path] = sha
        for model, proof in acoustic["checks_by_seed"][str(seed)]["checkpoint_validation"].items():
            by_path[root / f"stage6/seed{seed}/{model}/best.pt"] = proof["checkpoint_sha256"]
    for path, sha in by_path.items():
        if file_digest(path, "sha256") != sha:
            raise ValueError(f"Checkpoint SHA-256 changed: {path}")
    return by_path


def run_records(root, seeds):
    records = []
    for stage, aggregate, runs in ((4, "evaluation", ("clean", "image")),
                                   (5, "comparison", (".", "semantic", "evaluation")),
                                   (6, "comparison", (".", "image", "semantic", "evaluation"))):
        folder = root / f"stage{stage}"
        files = [folder / aggregate / "run.json"]
        for seed in seeds:
            files.extend(folder / f"seed{seed}" / run / "run.json" for run in runs)
        for path in files:
            log = read_json(path)
            if log["status"] != "DONE" or log["exit_code"] != 0:
                raise ValueError(f"Incomplete run: {path}")
            records.append({"stage": stage, "log": path.as_posix(), "exit_code": log["exit_code"],
                            "command_json": json.dumps(log["command"], ensure_ascii=False),
                            "start_utc": log["start_utc"], "end_utc": log["end_utc"],
                            "python": log["environment"]["python"], "torch": log["environment"]["versions"]["torch"],
                            "device": log["environment"]["device"]})
    return records


def verify(root, out):
    clean, awgn, acoustic, data, sweep_rows = verify_comparisons(root)
    checkpoints = verify_checkpoints(root, awgn, acoustic)
    runs = run_records(root, awgn["training_seeds"])
    channel = acoustic["channel_audit"]
    if file_digest(channel["channel_profile"], "sha256") != channel["channel_profile_sha256"]:
        raise ValueError("The Stage 6 channel audit has changed")
    recording = Path(channel["recording"])
    recording_verified = recording.is_file()
    if recording_verified and file_digest(recording, "sha256") != channel["recording_sha256"]:
        raise ValueError("The local Black recording differs from the audited source")
    banks = [Path(window["profile"]["bank_path"]) for window in channel["windows"].values()]
    for path, window in zip(banks, channel["windows"].values()):
        if file_digest(path, "sha256") != window["profile"]["bank_sha256"]:
            raise ValueError(f"CIR bank SHA-256 changed: {path}")

    artifacts = {
        "Stage 2 dataset audit": [root / "data_audit/stage2" / name for name in
                                  ("STAGE2_REPORT.md", "subpipe_profile.csv", "environment_profile.csv",
                                   "message_budget.csv", "split_manifest.csv", "label_mapping.json", "sample_rgb_mask_overlay.png")],
        "Stage 3 channel audit": [root / "channel_audit/stage3" / name for name in
                                  ("STAGE3_REPORT.md", "channel_profile.json", "pdp.png", "window_validation.csv",
                                   "packet_checks.csv", "noise_psd.png")],
        "Stage 4 clean and image baselines": [root / name for name in (
            "stage4/STAGE4_REPORT.md", "stage4/evaluation/metrics.csv", "stage4/evaluation/checkpoint_validation.csv")],
        "Stage 5 AWGN study": [root / "stage5/STAGE5_REPORT.md", *(root / "stage5/comparison" / name for name in
            ("metrics.csv", "seed_summary.csv", "paired_deltas.csv", "paired_summary.csv", "iou_vs_snr.pdf", "iou_vs_snr.png"))],
        "Stage 6 mismatch study": [root / "stage6/STAGE6_REPORT.md", *(root / "stage6/comparison" / name for name in
            ("metrics.csv", "seed_summary.csv", "paired_deltas.csv", "paired_summary.csv", "channel_windows.csv",
             "paired_cir_packets.csv", "mismatch_heatmap.pdf", "mismatch_heatmap.png"))],
        "Additional k sweep": [root / "exp1/unet/iou_vs_channel_uses.png", root / "seed_metrics_summary.csv"],
        "Submission references": [Path("docs") / name for name in
                                  ("submission_requirements.md", "data_sources.md", "mission_and_message_spec.md",
                                   "parameter_definitions.md", "limitations.md")],
        "CIR bank": banks,
        "Model checkpoint": list(checkpoints),
    }
    inventory = []
    for role, paths in artifacts.items():
        for path in paths:
            if path.suffix == ".pdf":
                with path.open("rb") as stream:
                    if stream.read(5) != b"%PDF-":
                        raise ValueError(f"Malformed figure PDF: {path}")
            inventory.append({"role": role, "path": path.as_posix(), "bytes": path.stat().st_size,
                              "sha256": file_digest(path, "sha256")})
    with run_directory(out, torch.device("cpu")) as out:
        write_csv(out / "artifact_manifest.csv", inventory)
        write_csv(out / "execution_log.csv", runs)
        json_file(out / "verification.json", {"dataset": clean["dataset"], "frames": data["labelled"],
                  "split_counts": data["split"]["counts"], "test_sample_ids": clean["test_sample_ids"],
                  "split_boundary_gap_s": data["split"]["gap_s"], "training_seeds": awgn["training_seeds"],
                  "k": awgn["k"], "test_snrs_db": awgn["test_snrs_db"], "checkpoint_files": len(checkpoints),
                  "recorded_runs": len(runs), "artifacts": len(inventory), "awgn_model_rows": awgn["metrics_rows"] - len(awgn["training_seeds"]),
                  "mismatch_model_rows": acoustic["metrics_rows"], "additional_k_rows": sweep_rows,
                  "same_awgn_metrics_in_both_studies": True, "black_cir_banks": len(banks),
                  "black_recording_rehashed": recording_verified,
                  "black_recording_sha256": channel["recording_sha256"]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results-dir", type=Path, default=Path("results"))
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    out = args.out or args.results_dir / "stage7"
    verify(args.results_dir, out)
    print(out)


if __name__ == "__main__":
    main()
