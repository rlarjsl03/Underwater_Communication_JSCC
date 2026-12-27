"""Command-line interface for the Underwater JSCC Parameter Analyzer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from analysis.cir_metrics import NoiseFloorPolicy
from analysis.pipeline import analyze_uwa_dataset
from analysis.results import analyze_experiment_results
from analysis.synthetic_validation import run_synthetic_validation
from data_adapters.subpipe import analyze_subpipe
from data_adapters.suim import analyze_suim
from data_adapters.uwa_channels import inspect_channel, inspect_noise
from data_adapters.watermark import inspect_watermark
from experiment.config_export import build_experiment_plan, export_plan_bundle
from experiment.measured_replay import replay_passband
from recommend.parameter_rules import build_recommendation


def _json_output(payload, destination: str | None) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if destination:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(path.resolve())
    else:
        print(text, end="")


def _pipeline_label(value: str | None):
    if value is None:
        return None
    items = [item.strip() for item in value.split(",")]
    if len(items) == 1:
        return int(items[0])
    if len(items) == 3:
        return tuple(int(item) for item in items)
    raise argparse.ArgumentTypeError("pipeline label must be one class ID or R,G,B")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect-uwa", help="Validate UWA MAT/HDF5 fields without full analysis")
    inspect.add_argument("--channel", required=True)
    inspect.add_argument("--noise")
    inspect.add_argument("--checksum", action="store_true")
    inspect.add_argument("--out")

    uwa = sub.add_parser("uwa", help="Run full measured UWA analysis and recommendations")
    uwa.add_argument("--channel", required=True)
    uwa.add_argument("--noise")
    uwa.add_argument("--out-dir", default="results/parameter_analyzer")
    uwa.add_argument("--max-snapshots", type=int)
    uwa.add_argument("--noise-margin-db", type=float, default=6.0)
    uwa.add_argument("--peak-relative-db", type=float, default=-30.0)
    uwa.add_argument("--noise-samples", type=int, default=1 << 16)

    images = sub.add_parser("images", help="Analyze SubPipe or SUIM images/labels")
    images.add_argument("--dataset", choices=("subpipe", "suim"), required=True)
    images.add_argument("--root", required=True)
    images.add_argument("--split", choices=("train_val", "TEST"), default="train_val")
    images.add_argument("--pipeline-label", type=_pipeline_label)
    images.add_argument("--symbol-rate", type=float, default=2000.0)
    images.add_argument("--out")

    watermark = sub.add_parser("watermark", help="Inventory a local official Watermark MATLAB release")
    watermark.add_argument("--root", required=True)
    watermark.add_argument("--out")

    recommend = sub.add_parser("recommend", help="Build recommendation/configs from analysis JSON")
    recommend.add_argument("--analysis")
    recommend.add_argument("--out-dir", default="configs/generated")
    recommend.add_argument("--channel-uses", type=int, default=1024)

    results = sub.add_parser("results", help="Analyze existing PSNR/SSIM result CSVs")
    results.add_argument("--root", default="results")
    results.add_argument("--out-dir")

    synthetic = sub.add_parser("synthetic-check", help="Validate RMS delay and Doppler math analytically")
    synthetic.add_argument("--out")

    replay = sub.add_parser("replay", help="Official replay of a real passband .npy waveform")
    replay.add_argument("--channel", required=True)
    replay.add_argument("--input", required=True, help="1-D real NumPy .npy")
    replay.add_argument("--sample-rate", type=float, required=True)
    replay.add_argument("--receiver", type=int, action="append", default=None)
    replay.add_argument("--start-index", type=int)
    replay.add_argument("--bandwidth-hz", type=float, help="Documented channel passband width")
    replay.add_argument("--noise")
    replay.add_argument("--snr", type=float)
    replay.add_argument("--output", required=True)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "inspect-uwa":
        payload = {"channel": inspect_channel(args.channel, checksum=args.checksum)}
        payload["noise"] = inspect_noise(args.noise, checksum=args.checksum) if args.noise else None
        _json_output(payload, args.out)
        return 0
    if args.command == "uwa":
        policy = NoiseFloorPolicy(
            noise_margin_db=args.noise_margin_db,
            peak_relative_limit_db=args.peak_relative_db,
        )
        result = analyze_uwa_dataset(
            args.channel,
            noise_path=args.noise,
            output_directory=args.out_dir,
            max_snapshots=args.max_snapshots,
            noise_floor_policy=policy,
            noise_sample_count=args.noise_samples,
        )
        print(json.dumps(result["artifact_manifest"], indent=2, ensure_ascii=False))
        return 0
    if args.command == "images":
        payload = (
            analyze_subpipe(
                args.root,
                pipeline_label=args.pipeline_label,
                symbol_rate=args.symbol_rate,
            )
            if args.dataset == "subpipe"
            else analyze_suim(args.root, split=args.split, symbol_rate=args.symbol_rate)
        )
        _json_output(payload, args.out)
        return 0
    if args.command == "watermark":
        _json_output(inspect_watermark(args.root), args.out)
        return 0
    if args.command == "recommend":
        analysis = (
            json.loads(Path(args.analysis).read_text(encoding="utf-8"))
            if args.analysis else None
        )
        recommendation = build_recommendation(analysis)
        plan = build_experiment_plan(recommendation, channel_uses=args.channel_uses)
        written = export_plan_bundle(args.out_dir, plan)
        _json_output(
            {
                "recommendation": recommendation,
                "written": [str(path.resolve()) for path in written],
            },
            str(Path(args.out_dir) / "recommendation_and_manifest.json"),
        )
        return 0
    if args.command == "results":
        result = analyze_experiment_results(args.root, args.out_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.command == "synthetic-check":
        result = run_synthetic_validation()
        _json_output(result, args.out)
        return 0 if result["all_passed"] else 1
    if args.command == "replay":
        waveform = np.load(args.input, allow_pickle=False)
        result = replay_passband(
            waveform,
            args.sample_rate,
            args.channel,
            receiver_indices=args.receiver or [0],
            start_index=args.start_index,
            noise_path=args.noise,
            post_channel_snr_db=args.snr,
            measured_bandwidth_hz=args.bandwidth_hz,
        )
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, result.passband_received)
        _json_output(result.diagnostics, str(destination.with_suffix(".json")))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    sys.exit(main())

