"""Train the Black surrogate pair and evaluate it alongside the Stage 5 AWGN pair."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import _bootstrap  # noqa: F401

from data_adapters.subpipe_segmentation import json_file
from data_adapters.uwa_channels import file_digest
from experiment.task_runs import dataset_identity, digest, read_yaml, resolve_profile, run_directory, runtime, write_yaml
from src.channels.surrogate import CIRBank


def verified_windows(template, audit_path, k, recording=None):
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    channel = audit["channel"]
    if audit["status"] != "MEASURED" or channel["codename"] != "black":
        raise ValueError("Stage 6 requires the audited Black measurement")
    recording_hash = channel["channel_file_sha256"]
    raw_path = Path(channel["path"]) if recording is None else recording
    if raw_path.is_file():
        if file_digest(raw_path, "sha256") != recording_hash:
            raise ValueError(f"Black recording SHA-256 differs from the audit: {raw_path}")
    elif recording is not None:
        raise FileNotFoundError(recording)

    conditions = template["evaluation"]["conditions"]
    references = {"train": template["train_channel"], "val": template["val_channel"],
                  "matched": conditions["matched"], "test": conditions["mismatch"]}
    fs_time = channel["fs_time_hz"]
    previous_end = None
    windows = {}
    for name, reference in references.items():
        spec = resolve_profile(reference)
        window_info = audit["windows"][name]
        bank_info = audit["surrogate_banks"][name]
        start, end = window_info["indices"]
        start_s, end_s = window_info["interval_s"]
        if (not 0 <= start < end <= channel["snapshot_count"]
                or not math.isclose(start / fs_time, start_s, abs_tol=1e-9, rel_tol=0.)
                or not math.isclose(end / fs_time, end_s, abs_tol=1e-9, rel_tol=0.)
                or (previous_end is not None and (start - previous_end) / fs_time < audit["guard_s_between_windows"])):
            raise ValueError(f"Black window {name} overlaps, violates the audit gap, or exceeds the recording")
        if (spec["kind"] != "measured_surrogate" or spec["provenance"] != "DERIVED" or spec["window"] != name
                or spec["interval_s"] != window_info["interval_s"] or spec["recording_sha256"] != recording_hash
                or spec["bank_sha256"] != bank_info["sha256"] or spec["symbol_rate_sps"] != audit["symbol_rate_sps"]):
            raise ValueError(f"Black profile {name} differs from the audited window")
        audited_bank = audit_path.parent / bank_info["path"]
        if digest(audited_bank) != spec["bank_sha256"]:
            raise ValueError(f"Re-audited bank bytes have changed: {audited_bank}")
        bank = CIRBank.load(spec["bank_path"], spec["bank_sha256"])
        if (bank.taps.shape[0] != end - start or bank.fs_time != fs_time or bank.symbol_rate != spec["symbol_rate_sps"]
                or list(bank.delays) != spec["delays_symbols"] or list(bank.delays) != bank_info["delays_symbols"]):
            raise ValueError(f"Black bank sampling or taps differ from the audit for {name}")
        bank.packet_start_indices(k, [])  # Check the complete packet fits in the available snapshots.
        windows[name] = {"profile": spec, "snapshot_indices": [start, end], "audited_bank": audited_bank.as_posix(),
                         "gap_before_s": (start - previous_end) / fs_time if previous_end is not None else None}
        previous_end = end
    return {"channel_profile": audit_path.as_posix(), "channel_profile_sha256": digest(audit_path),
            "recording_sha256": recording_hash, "recording_checked": raw_path.is_file(), "recording": raw_path.as_posix(),
            "fs_time_hz": fs_time, "receiver_index": channel["selected_receiver"], "windows": windows}


def stage6_config(stage5, output, seed, reference, template):
    prior = stage5 / f"seed{seed}"
    config = read_yaml(prior / "awgn.yaml")
    previous = json.loads((prior / "evaluation/evaluation_summary.json").read_text(encoding="utf-8"))
    if (config["seed"] != seed or config["k"] != reference["k"] or config["train_snr_db"] != reference["train_snr_db"]
            or config["test_snr_db"] != reference["test_snrs_db"] or dataset_identity(config["dataset"]) != reference["dataset"]
            or config["evaluation_noise_seed"] != reference["evaluation_noise_seed"]
            or previous["test_sample_ids"] != reference["test_sample_ids"]
            or json.loads((prior / "run.json").read_text(encoding="utf-8"))["exit_code"] != 0):
        raise ValueError(f"Stage 5 seed {seed} differs from the verified test protocol")
    awgn_models = config["evaluation"]["checkpoints"]
    if ({(entry["training"], entry["model"]) for entry in awgn_models} != {("awgn", "image"), ("awgn", "semantic")}
            or len(awgn_models) != 2
            or any(previous["checkpoints"].get(entry["path"]) != digest(entry["path"]) for entry in awgn_models)):
        raise ValueError(f"Stage 5 AWGN checkpoints failed integrity verification for seed {seed}")

    black_models = [{"training": "black_surrogate", "model": kind,
                     "path": (output / kind / "best.pt").as_posix()} for kind in ("image", "semantic")]
    config.update(output_root=output.as_posix(), train_channel=template["train_channel"], val_channel=template["val_channel"],
                  evaluation_output=(output / "evaluation").as_posix(),
                  evaluation={"checkpoints": [*awgn_models, *black_models], "conditions": {
                      **template["evaluation"]["conditions"], "awgn": config["train_channel"]}})
    return config


def run_seed(stage5, output, seed, reference, template, audit):
    path = output / f"seed{seed}"
    config = stage6_config(stage5, path, seed, reference, template)
    with run_directory(path, runtime(config)) as out:
        json_file(out / "channel_audit.json", audit)
        yaml_path = out / "black.yaml"
        write_yaml(yaml_path, config)
        for kind in ("image", "semantic"):
            subprocess.run([sys.executable, "-u", "scripts/train_jscc.py", "--config", str(yaml_path), "--model", kind],
                           check=True)
        subprocess.run([sys.executable, "-u", "scripts/evaluate.py", "--config", str(yaml_path)], check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage5", type=Path, default=Path("results/stage5"))
    cli.add_argument("--channel-profile", type=Path, default=Path("results/channel_audit/stage3/channel_profile.json"))
    cli.add_argument("--recording", type=Path, help="Black MAT file if it has moved since the channel audit")
    cli.add_argument("--out", type=Path, default=Path("results/stage6"))
    cli.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = cli.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        cli.error("Training seeds must be distinct")
    reference = json.loads((args.stage5 / "comparison/evaluation_summary.json").read_text(encoding="utf-8"))
    template = read_yaml("configs/exp2_mismatch.yaml")
    audit = verified_windows(template, args.channel_profile, reference["k"], args.recording)
    for seed in args.seeds:
        run_seed(args.stage5, args.out, seed, reference, template, audit)


if __name__ == "__main__":
    main()
