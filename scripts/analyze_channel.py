"""Inspect, analyze, and partition an official UWA channel recording."""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from analysis.channel_profile import analyze_channel
from data_adapters.uwa_channels import UWAAdapterError, inspect_channel, inspect_noise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--channel", required=True, type=Path)
    cli.add_argument("--noise", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--inspect", action="store_true")
    cli.add_argument("--receiver", type=int, default=0)
    cli.add_argument("--bandwidth-hz", type=float)
    cli.add_argument("--symbol-rate", type=float, default=2000.)
    cli.add_argument("--guard-seconds", type=float, default=1.)
    cli.add_argument("--noise-seed", type=int, default=42)
    cli.add_argument("--diagnostics", action="store_true",
                     help="Audit tracking, array normalization, frequency coherence and window approximation")
    args = cli.parse_args()
    try:
        if args.inspect:
            result = {"channel": inspect_channel(args.channel, checksum=True)}
            if args.noise:
                result["noise"] = inspect_noise(args.noise, checksum=True)
            print(json.dumps(result, indent=2))
            return
        profile = analyze_channel(args.channel, args.out, noise_path=args.noise, receiver=args.receiver,
                                  bandwidth_hz=args.bandwidth_hz, symbol_rate=args.symbol_rate,
                                  guard_seconds=args.guard_seconds, noise_seed=args.noise_seed,
                                  diagnostics=args.diagnostics)
        print(f"{profile['status']}: channel and window statistics at {args.out}")
    except (ValueError, OSError, UWAAdapterError) as exc:
        cli.exit(2, f"Channel analysis unavailable: {exc}\n")


if __name__ == "__main__":
    main()
