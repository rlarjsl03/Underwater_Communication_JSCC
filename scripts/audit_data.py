"""Audit SubPipe Cam0, annotations, telemetry, and train/val/test assignment."""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from data_adapters.subpipe_segmentation import audit_subpipe, inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subpipe-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inspect", action="store_true", help="Read real codes/headers without assuming a mapping")
    parser.add_argument("--background", type=int, nargs="+", default=[0])
    parser.add_argument("--pipeline", type=lambda v: int(v, 0), nargs="+", default=[1, 0x800000])
    parser.add_argument("--ignore", type=int, nargs="*", default=[])
    parser.add_argument("--temporal-blocks", action="store_true", help="Allow time blocks for flat SubPipeMini")
    parser.add_argument("--val-groups", nargs="+")
    parser.add_argument("--test-groups", nargs="+")
    parser.add_argument("--gap-s", type=float, default=5.)
    parser.add_argument("--tolerance-s", type=float, default=.30)
    parser.add_argument("--symbol-rate", type=float, default=2000.)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--channel-profile", type=Path)
    parser.add_argument("--synthetic-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.inspect:
            frames, logs, orphaned, _ = inventory(args.subpipe_root.resolve())
            codes = sorted({int(code) for row in frames for code in json.loads(row["raw_pixel_counts"])})
            print(json.dumps({"frames": len(frames), "pairs": sum(bool(row["label"]) for row in frames),
                              "orphan_labels": len(orphaned), "raw_codes": codes,
                              "telemetry": [{key: log[key] for key in ("path", "headers", "time_field")}
                                            for log in logs]}, indent=2))
            return
        channel = json.loads(args.channel_profile.read_text(encoding="utf-8")) if args.channel_profile else None
        status = audit_subpipe(args.subpipe_root, args.out, background=args.background, pipeline=args.pipeline,
                               ignore_codes=args.ignore, allow_time_blocks=args.temporal_blocks,
                               gap_s=args.gap_s, tolerance_s=args.tolerance_s, k=args.k,
                               symbol_rate=args.symbol_rate, synthetic=args.synthetic_test, channel_profile=channel,
                               val_groups=args.val_groups, test_groups=args.test_groups)
        print(f"{status['type']}: {status['labelled']}/{status['frames']} pairs, "
              f"split {status['split']['status']}, artifacts at {args.out}")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Data audit unavailable: {exc}\n")


if __name__ == "__main__":
    main()
