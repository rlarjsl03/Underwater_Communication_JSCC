"""Audit completed SubPipe comparisons without retraining and export the paper evidence."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
from statistics import mean, stdev

import _bootstrap  # noqa: F401
from PIL import Image
import torch

from analysis.paper_figures import write_figures
from data_adapters.splits import split_leakage_report
from data_adapters.subpipe_segmentation import json_file, sha256, write_csv
from data_adapters.uwa_channels import file_digest
from experiment.task_runs import dataset, dataset_identity, load_clean, loader, read_yaml, run_directory, score
from src.channels.surrogate import CIRBank, PairedChannel, sample_seed
from src.models.task import CleanSegmentation, build_jscc
from summarize_stage5 import read_csv, read_json
from summarize_stage6 import trace_packets
from verify_handoff import verify_checkpoints, verify_comparisons


SCORES = ("pipeline_iou", "miou", "psnr_db", "ssim")
COUNTS = ("valid_pixels", "pipeline_gt_pixels", "pipeline_union_pixels", "pipeline_pred_pixels")
CHANNELS = {"awgn": "AWGN", "black_surrogate": "Black CIR surrogate", "matched": "Black nominal holdout",
            "mismatch": "Black late holdout", "none": "No channel"}
MODELS = {"clean": "M0 Clean Segmentation", "image": "M1 Image DeepJSCC", "semantic": "P Semantic JSCC"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_dataset(root, audit):
    manifest = read_csv(root / "data_audit/stage2/split_manifest.csv")
    source = Path(audit["root"])
    for record in manifest:
        for field in ("image", "label"):
            path = source / record[field]
            require(file_digest(path, "sha256") == record[f"{field}_sha256"], f"Changed source file: {path}")
        with Image.open(source / record["image"]) as rgb, Image.open(source / record["label"]) as label:
            require(rgb.size == label.size and sha256(rgb.convert("RGB").tobytes()) == record["image_pixels_sha256"],
                    f"Decoded RGB or label geometry differs: {record['sample_id']}")
        record["timestamp_s"] = float(record["timestamp_s"])
    checks = split_leakage_report(manifest, audit["split"]["gap_s"])
    require(all(row["status"] == "PASS" for row in checks), "A group, time or image overlap crosses the split")
    require(Counter(row["split"] for row in manifest) == audit["split"]["counts"], "Split count changed")
    return checks


def key(row):
    return (row.get("training", "none"), row.get("evaluation_channel", "none"), row["model"],
            int(row["k"]), float(row["test_snr_db"]) if row["test_snr_db"] else None, int(row["train_seed"]))


def equal_metrics(actual, archived, fields=SCORES):
    for field in fields:
        value, expected = actual[field], archived[field]
        if expected in ("", None):
            require(value in ("", None), f"Unexpected value for {field}: {value}")
        else:
            require(value not in ("", None) and math.isclose(float(value), float(expected), abs_tol=1e-7, rel_tol=0),
                    f"Recalculated {field} differs: {value} vs {expected}")


def pooled_metrics(frames):
    tn, fp, fn, tp = (sum(int(r[field]) for r in frames) for field in
                      ("true_background", "false_pipeline", "missed_pipeline", "intersection_pipeline"))
    pipe = tp / (tp + fp + fn)
    bg = tn / (tn + fp + fn)
    out = {"pipeline_iou": pipe, "miou": (bg + pipe) / 2, "background_iou": bg, "valid_pixels": tn + fp + fn + tp,
           "pipeline_gt_pixels": tp + fn, "pipeline_union_pixels": tp + fp + fn, "pipeline_pred_pixels": tp + fp}
    for field in ("psnr_db", "ssim"):
        values = [float(row[field]) for row in frames if row[field]]
        require(len(values) in (0, len(frames)), f"Partial frame coverage for {field}")
        out[field] = mean(values) if values else None
    return out


def validate_frames(rows, frames, ids, noise_seed=None, targets=None):
    indexed = defaultdict(list)
    for frame in frames:
        indexed[key(frame)].append(frame)
        if targets is not None:
            sample = frame["sample_id"]
            require(targets.get(sample) == (int(frame["valid_pixels"]), int(frame["pipeline_gt_pixels"])),
                    f"Mask pixel counts differ for {sample}")
    require(len(rows) == len(indexed) and {key(row) for row in rows} == indexed.keys(), "Frame/condition coverage differs")
    for row in rows:
        group = indexed[key(row)]
        require([frame["sample_id"] for frame in group] == ids and int(row["images"]) == len(ids), "Test IDs/order differ")
        if noise_seed is not None:
            require(all(int(frame["noise_seed"]) == noise_seed for frame in group), "Per-frame noise seed differs")
        equal_metrics(pooled_metrics(group), row, (*SCORES, *COUNTS, "background_iou"))
    return len(frames)


def check_training_checkpoint(path, sha, spec, seed, k, identity, parent, profile, split):
    require(file_digest(path, "sha256") == sha, f"Checkpoint file changed: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = read_yaml(path.with_name("config_resolved.yaml"))
    training = read_json(path.with_name("training_summary.json"))
    log = read_json(path.with_name("run.json"))
    history = read_csv(path.with_name("history.csv"))
    if spec == "image":
        best = min(history, key=lambda item: float(item["val_loss"]))
    else:
        best = max(history, key=lambda item: (float(item["val_pipeline_iou"] or -1), -float(item["val_loss"])))
    require(payload["kind"] == spec and payload["seed"] == seed and payload["k"] == k
            and payload["task_architecture"] == "unet" and payload["dataset"] == dataset_identity(config["dataset"]) == identity
            and log["exit_code"] == 0 and training["checkpoint_sha256"] == sha
            and training["epochs_run"] == len(history) == config["epochs"] == 24
            and (training["train_images"], training["val_images"]) == (split["train"], split["val"])
            and payload["epoch"] == int(best["epoch"]) == training["best_epoch"]
            and payload["channel"] == profile and payload["clean_checkpoint_sha256"] == parent,
            f"Training, lineage or validation selection differs: {path}")
    require(config["batch_size"] == 8 and config["foreground_weight"] == 2
            and config["learning_rate"] == (.002 if spec == "clean" else .0015), f"Controller config changed: {path}")
    if spec != "clean":
        require(payload["train_snr_db"] == 10 and config["validation_noise_seed"] == 3201,
                f"Training SNR or validation seed differs: {path}")
    model = CleanSegmentation("unet") if spec == "clean" else build_jscc(spec, k, None, "unet")
    model.load_state_dict(payload["model"])
    return payload


def evaluation_paths(root, seed):
    for k in (512, 1024, 2048):
        if k == 1024:
            yield root / f"stage5/seed{seed}/evaluation", k
        else:
            base = root / f"exp1/k{k}/unet"
            yield (base if seed == 42 else base / f"seed{seed}") / "evaluation", k
    yield root / f"stage6/seed{seed}/evaluation", 1024


def verify_primary(root, clean, awgn, acoustic, split):
    identity = clean["dataset"]
    ids = clean["test_sample_ids"]
    noise = awgn["evaluation_noise_seed"]
    validated = verify_checkpoints(root, awgn, acoustic)
    rows = [dict(row, training="none", evaluation_channel="none", channel_provenance="NOT_APPLICABLE",
                 source=(root / "stage4/evaluation/metrics.csv").as_posix())
            for row in read_csv(root / "stage4/evaluation/metrics.csv") if row["model"] == "clean"]
    clean_frames = [row for row in read_csv(root / "stage4/evaluation/per_frame.csv") if row["model"] == "clean"]
    targets = {frame["sample_id"]: (int(frame["valid_pixels"]), int(frame["pipeline_gt_pixels"])) for frame in clean_frames}
    frame_count = validate_frames(rows, clean_frames, ids, targets=targets)
    windows = acoustic["channel_audit"]["windows"]
    checkpoints, evaluations = {}, []
    for seed in awgn["training_seeds"]:
        parent = root / f"stage4/seed{seed}/clean/best.pt"
        info = check_training_checkpoint(parent, validated[parent], "clean", seed, 0, identity, None, None, split)
        checkpoints[parent] = info
        for folder, k in evaluation_paths(root, seed):
            config = read_yaml(folder / "config_resolved.yaml")
            report = read_json(folder / "evaluation_summary.json")
            log = read_json(folder / "run.json")
            require(log["exit_code"] == 0 and report["test_sample_ids"] == ids and report["identity"] == identity
                    and report["paired_noise_seed"] == noise and config["seed"] == seed and config["k"] == k
                    and config["train_snr_db"] == 10 and config["test_snr_db"] == awgn["test_snrs_db"]
                    and not dataset(config["dataset"], "test").augment
                    and file_digest(config["clean_checkpoint"], "sha256") == validated[parent], f"Protocol differs: {folder}")
            entries = {(row["training"], row["model"]): Path(row["path"]) for row in config["evaluation"]["checkpoints"]}
            acoustic_suite = "stage6" in folder.parts
            expected_training = ("awgn", "black_surrogate") if acoustic_suite else ("awgn",)
            expected_channels = ("awgn", "matched", "mismatch") if acoustic_suite else ("awgn",)
            require(entries.keys() == {(t, m) for t in expected_training for m in ("image", "semantic")},
                    f"Incomplete paired checkpoints: {folder}")
            profiles = config["resolved_channels"]
            require(profiles.keys() == set(expected_channels) and profiles["awgn"]["kind"] == "awgn", f"Unexpected channel: {folder}")
            if acoustic_suite:
                require(profiles["matched"] == windows["matched"]["profile"] and profiles["mismatch"] == windows["test"]["profile"],
                        "Held-out profile differs from the Black audit")
            for (training, model), filename in entries.items():
                train_profile = profiles["awgn"] if training == "awgn" else windows["train"]["profile"]
                sha = report["checkpoints"][filename.as_posix()]
                if filename not in checkpoints:
                    checkpoints[filename] = check_training_checkpoint(filename, sha, model, seed, k, identity,
                                                                      validated[parent], train_profile, split)
                    if training == "black_surrogate":
                        require(read_yaml(filename.with_name("config_resolved.yaml"))["validation_channel"] == windows["val"]["profile"],
                                f"Validation selected from a different CIR interval: {filename}")
                else:
                    require(sha == file_digest(filename, "sha256"), f"A repeated evaluation used different weights: {filename}")
            measures = [dict(row, source=(folder / "metrics.csv").as_posix()) for row in read_csv(folder / "metrics.csv")]
            coverage = {(t, c, m, k, snr, seed) for (t, m) in entries for c in expected_channels for snr in awgn["test_snrs_db"]}
            require({key(row) for row in measures} == coverage and len(measures) == len(coverage) == report["metrics_rows"],
                    f"Unexpected condition grid: {folder}")
            frames = read_csv(folder / "per_frame.csv")
            require(report["per_frame_rows"] == len(frames), f"Incomplete frame log: {folder}")
            frame_count += validate_frames(measures, frames, ids, noise, targets)
            for row in measures:
                filename = entries[row["training"], row["model"]]
                profile = profiles[row["evaluation_channel"]]
                require(Path(row["checkpoint"]) == filename and int(row["best_epoch"]) == checkpoints[filename]["epoch"]
                        and row["dataset_type"] == identity["type"] and row["test_manifest_sha256"] == identity["manifest_sha256"]
                        and row["channel_provenance"] == profile["provenance"] and row["channel_window"] == profile.get("window", "")
                        and int(row["noise_seed"]) == noise and float(row["train_snr_db"]) == 10
                        and abs(float(row["mean_tx_power"]) - 1.) <= 2e-6, f"Comparison metadata differs: {folder}")
            rows.extend(measures)
            evaluations.append((folder, config, entries, measures))
    return rows, checkpoints, frame_count, evaluations


def verify_channel(root, acoustic, awgn):
    audit = acoustic["channel_audit"]
    primary = read_json(Path(audit["channel_profile"]))
    noise = primary["noise"]["metadata"]
    require(file_digest(audit["channel_profile"], "sha256") == audit["channel_profile_sha256"]
            and file_digest(audit["recording"], "sha256") == audit["recording_sha256"]
            and file_digest(noise["path"], "sha256") == noise["sha256"], "Black input or audit changed")
    previous_end = 0
    for name, entry in audit["windows"].items():
        start, end = entry["snapshot_indices"]
        info = entry["profile"]
        bank = CIRBank.load(info["bank_path"], info["bank_sha256"])
        require(file_digest(entry["audited_bank"], "sha256") == info["bank_sha256"]
                and previous_end <= start < end and end - start == len(bank.taps), f"Invalid Black window: {name}")
        previous_end = end
    trace = trace_packets(audit, awgn)
    saved = read_csv(root / "stage6/comparison/paired_cir_packets.csv")
    require([{key: str(value) for key, value in row.items()} for row in trace] == saved, "Paired paths or noise seeds differ")
    return len(trace)


@torch.inference_mode()
def live_checks(evaluations, checkpoints, identity, noise_seed, clean_row):
    device = torch.device("cpu")
    checks = []
    clean_checked = False
    for folder, config, entries, rows in evaluations:
        if config["seed"] != 42 or (config["k"] == 1024 and "stage5" in folder.parts):
            continue
        batches = loader(dataset(config["dataset"], "test"), config, "test")
        base = load_clean(config["clean_checkpoint"], identity, device, "unet").eval()
        if not clean_checked:
            measured, _, _ = score("clean", base, None, batches, device, config, per_frame=True)
            equal_metrics(measured, clean_row, (*SCORES, *COUNTS))
            clean_checked = True
        subset = next(iter(batches))
        ids = subset["sample_id"]
        path_seeds = [sample_seed(noise_seed, identifier, "propagation") for identifier in ids]
        for training in dict.fromkeys(t for t, _ in entries):
            models = {}
            for kind in ("image", "semantic"):
                model = build_jscc(kind, config["k"], None, "unet").eval()
                model.load_state_dict(checkpoints[entries[training, kind]]["model"])
                models[kind] = model
            for name, profile in config["resolved_channels"].items():
                channel = PairedChannel(profile)
                tx_errors, snr_errors, standard_noise = [], [], []
                for kind, model in models.items():
                    archived = next(row for row in rows if key(row) == (training, name, kind, config["k"], 10., 42))
                    result, _, _ = score(kind, model, base if kind == "image" else None, batches, device, config,
                                         channel=channel, snr=10., noise_seed=noise_seed, per_frame=True)
                    equal_metrics(result, archived, (*SCORES, *COUNTS))
                    z = model.encode(subset["image"])
                    require(z.is_complex() and z.shape == (len(ids), config["k"]), "Unexpected live channel tensor")
                    tx_errors.append(float((z.abs().square().mean(1) - 1.).abs().max()))
                    pre_noise = channel.bank(z, path_seeds) if channel.bank is not None else z
                    rx = channel(z, snr_db=10., identifiers=ids, seed=noise_seed)
                    n = rx - pre_noise
                    power = n.abs().square().mean(1, keepdim=True)
                    verified_snr = 10. * (pre_noise.abs().square().mean(1, keepdim=True) / power).log10()
                    snr_errors.append(float((verified_snr - 10.).abs().max()))
                    standard_noise.append(n / power.sqrt())
                noise_error = float((standard_noise[0] - standard_noise[1]).abs().max())
                require(max(tx_errors) <= 2e-6 and max(snr_errors) <= 2e-5 and noise_error <= 2e-6,
                        f"Live normalization or paired realization differs: {folder}/{training}/{name}")
                checks.append({"source": folder.as_posix(), "train_channel": training, "test_channel": name,
                               "k": config["k"], "snr_db": 10, "seed": 42, "metric_images_per_model": len(batches.dataset),
                               "signal_probe_images_per_model": len(ids), "max_unit_power_error": max(tx_errors),
                               "max_snr_error_db": max(snr_errors), "max_standard_noise_difference": noise_error})
    return checks, clean_checked


def summarize(rows):
    unique = {}
    for row in rows:
        point = key(row)
        if point in unique:
            equal_metrics(row, unique[point])
        else:
            unique[point] = row
    groups = defaultdict(list)
    for point, row in unique.items():
        groups[point[:-1]].append(row)
    results = []
    for (training, test, model, k, snr), group in sorted(groups.items()):
        names = (training, test)
        mismatch = ("NOT_APPLICABLE" if training == "none" else "NO" if names in
                    (("awgn", "awgn"), ("black_surrogate", "matched")) else "YES")
        case = ("clean_reference" if training == "none" else "matched_awgn" if names == ("awgn", "awgn") else
                "nominal_holdout" if names == ("black_surrogate", "matched") else "late_holdout" if names ==
                ("black_surrogate", "mismatch") else "cross_channel_transfer")
        channel_type = {"none": "NO_TRANSMISSION", "awgn": "CONTROLLED_BASEBAND_AWGN"}.get(
            test, "MEASURED_DERIVED_BASEBAND_SURROGATE")
        row = {"experiment": "EXP-0" if model == "clean" else "EXP-1/2" if case == "matched_awgn" and k == 1024
               else "EXP-1" if case == "matched_awgn" else "EXP-2", "dataset": group[0]["dataset_type"],
               "model": MODELS[model], "channel_uses": k, "train_snr_db": 10 if k else None, "test_snr_db": snr,
               "train_channel": CHANNELS[training], "test_channel": CHANNELS[test], "channel_mismatch": mismatch,
               "comparison_case": case, "test_channel_type": channel_type,
               "test_channel_provenance": group[0]["channel_provenance"],
               "test_frames": int(group[0]["images"]), "seed_count": len(group), "seeds": ";".join(str(r["train_seed"]) for r in group),
               "evidence_scope": "EXPLORATORY_SINGLE_MISSION_CONTROLLED_BENCHMARK",
               "source_metrics": ";".join(sorted({r["source"] for r in group}))}
        for field in SCORES:
            values = [float(entry[field]) for entry in group if entry[field]]
            row[f"{field}_mean"] = mean(values) if values else None
            row[f"{field}_std"] = stdev(values) if len(values) > 1 else None
        results.append(row)
    return sorted(results, key=lambda row: (row["experiment"] != "EXP-0", row["comparison_case"] != "matched_awgn",
                                            row["channel_uses"], row["train_channel"], row["test_channel"],
                                            row["test_snr_db"] or 0., row["model"])), unique


def deltas(unique):
    by_condition = defaultdict(list)
    for (training, test, model, k, snr, seed), row in unique.items():
        if model == "semantic":
            first = unique[training, test, "image", k, snr, seed]
            by_condition[training, test, k, snr].append(float(row["pipeline_iou"]) - float(first["pipeline_iou"]))
    return [{"training": training, "test": test, "k": k, "snr_db": snr, "seed_count": len(values),
             "positive_pairs": sum(value > 0 for value in values), "p_minus_m1_mean": mean(values),
             "p_minus_m1_std": stdev(values)} for (training, test, k, snr), values in by_condition.items()]


def inventory(root, primary):
    sources = [*Path().glob("*.py")]
    for folder in ("analysis", "data_adapters", "experiment", "recommend", "scripts", "src", "tests"):
        sources.extend(Path(folder).rglob("*.py"))
    rows = []
    for path in sorted(sources):
        compile(path.read_bytes(), str(path), "exec")
        rows.append({"path": path.as_posix(), "kind": "project_source", "status": "SYNTAX_OK",
                     "sha256": file_digest(path, "sha256")})
    hashes = {file_digest(path, "sha256") for path in primary}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.relative_to(root).parts[0] == "final_audit":
            continue
        ext = path.suffix.lower()
        if ext not in {".csv", ".pdf", ".png", ".pt"} and path.name != "run.json":
            continue
        row = {"path": path.as_posix(), "kind": ext.lstrip("."), "sha256": file_digest(path, "sha256"), "status": "READABLE"}
        if ext == ".csv":
            row["rows"] = len(read_csv(path))
        elif ext == ".png":
            with Image.open(path) as image:
                row["dimensions"] = "x".join(map(str, image.size))
                image.verify()
        elif ext == ".pdf":
            require(path.read_bytes().startswith(b"%PDF-"), f"Invalid paper figure: {path}")
        elif ext == ".pt":
            state = primary.get(path) or torch.load(path, map_location="cpu", weights_only=True)
            tensors = state["state_dict"] if "state_dict" in state else state["model"]
            require(tensors and all(torch.isfinite(tensor).all() for tensor in tensors.values()), f"Invalid checkpoint: {path}")
            row.update(model=state.get("kind", "legacy_image"), k=state.get("k"), architecture=state.get("task_architecture", "legacy"),
                       seed=state.get("seed"), checkpoint_scope="paper" if path in primary else
                       "synthetic" if state.get("synthetic") else "paper_replica" if row["sha256"] in hashes else "pilot")
        else:
            record = read_json(path)
            row.update(kind="run_log", status=record["status"], exit_code=record.get("exit_code"))
        rows.append(row)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("."), help="Directory for FINAL_RESULTS_TABLE.csv and PAPER_FIGURES")
    cli.add_argument("--audit-out", type=Path, default=Path("results/final_audit"), help="New directory for validation logs")
    args = cli.parse_args()
    root = Path("results")
    torch.set_num_threads(4)
    if args.audit_out.exists():
        raise FileExistsError(args.audit_out)
    clean, awgn, acoustic, data, _ = verify_comparisons(root)
    splits = verify_dataset(root, data)
    rows, checkpoints, frames, evaluations = verify_primary(root, clean, awgn, acoustic, data["split"]["counts"])
    packets = verify_channel(root, acoustic, awgn)
    clean_row = next(row for row in rows if row["model"] == "clean" and int(row["train_seed"]) == 42)
    replayed, clean_checked = live_checks(evaluations, checkpoints, clean["dataset"], awgn["evaluation_noise_seed"], clean_row)
    files = inventory(root, checkpoints)
    table, unique = summarize(rows)
    paired = deltas(unique)
    args.out.mkdir(parents=True, exist_ok=True)
    with run_directory(args.audit_out, torch.device("cpu")) as out:
        write_csv(args.out / "FINAL_RESULTS_TABLE.csv", table)
        write_figures(table, args.out / "PAPER_FIGURES")
        write_csv(out / "inventory.csv", files)
        write_csv(out / "split_checks.csv", splits)
        write_csv(out / "paired_pipeline_iou.csv", paired)
        json_file(out / "audit_checks.json", {"captured_rgb_mask_pairs": data["labelled"], "split_counts": data["split"]["counts"],
                  "test_sample_ids": clean["test_sample_ids"], "scope": clean["dataset"], "checkpoint_count": len(checkpoints),
                  "file_counts": dict(Counter(row["kind"] for row in files)), "evaluation_directories": len(evaluations),
                  "verified_condition_seed_rows": len(rows), "verified_frame_rows": frames, "unique_observations": len(unique),
                  "table_rows": len(table), "packet_traces_checked": packets, "live_clean_seed42": clean_checked,
                  "live_comparisons": replayed,
                  "max_logged_tx_power_error": max(abs(float(row["mean_tx_power"]) - 1.) for row in rows if row["k"] != "0")})
    print(f"Verified {len(rows)} seed rows and {frames} frame rows. Exported {len(table)} conditions.")


if __name__ == "__main__":
    main()
