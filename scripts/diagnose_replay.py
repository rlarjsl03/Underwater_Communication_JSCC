"""Run one short Black passband tone through the official replay API."""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from scipy.signal.windows import tukey

from data_adapters.subpipe_segmentation import json_file
from experiment.measured_replay import replay_passband


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--channel", required=True)
    cli.add_argument("--noise", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--start-index", type=int, default=50000)
    args = cli.parse_args()
    sample_rate = 96_000.
    time = np.arange(7680) / sample_rate
    signal = np.cos(2 * np.pi * 18_000 * time) * tukey(len(time), alpha=.2)
    replayed = replay_passband(signal, sample_rate, args.channel, receiver_indices=(0,),
                               start_index=args.start_index, noise_path=args.noise,
                               post_channel_snr_db=10., seed=42, measured_bandwidth_hz=12_500.)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_file(args.out, {**replayed.diagnostics, "sample_rate_hz": sample_rate,
                         "tone_hz": 18_000., "pulse_shaping": "Tukey taper (alpha=.2) on an unmodulated tone",
                         "transmit_samples": len(signal), "receive_shape": list(replayed.passband_received.shape),
                         "received_finite": bool(np.isfinite(replayed.passband_received).all()),
                         "pilot": None, "symbol_recovery_tested": False, "jscc_metrics": None})
    print(f"Official replay tone diagnostic, no symbol demodulation; {args.out}")


if __name__ == "__main__":
    main()
