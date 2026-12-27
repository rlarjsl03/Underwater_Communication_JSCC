"""Plot and summarize the recorded SubPipe experiment rows."""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from analysis.task_results import build_results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results-dir", type=Path, default=Path("results"))
    args = cli.parse_args()
    print(json.dumps(build_results(args.results_dir), indent=2))


if __name__ == "__main__":
    main()
