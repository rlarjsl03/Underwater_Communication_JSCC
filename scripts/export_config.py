"""Export nominal and held-out measured-derived surrogate YAML profiles."""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from data_adapters.subpipe_segmentation import write_csv
from recommend.parameter_profiles import export_profiles


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--channel-profile", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--checks-csv", type=Path, help="Export the per-window link constraint audit")
    args = cli.parse_args()
    try:
        profile = json.loads(args.channel_profile.read_text(encoding="utf-8"))
        nominal, _ = export_profiles(profile, args.channel_profile, args.out)
        if args.checks_csv:
            args.checks_csv.parent.mkdir(parents=True, exist_ok=True)
            write_csv(args.checks_csv, [
                {"window": name, "guard_policy": policy, "k": k, **checks}
                for name, policies in nominal["window_candidate_checks"].items()
                for policy, budgets in policies.items() for k, checks in budgets.items()
            ])
    except (OSError, ValueError, KeyError) as exc:
        cli.exit(2, f"Measured configuration unavailable: {exc}\n")
    print(f"Wrote {args.out} and {args.out.with_name('measured_mismatch.yaml')}")


if __name__ == "__main__":
    main()
