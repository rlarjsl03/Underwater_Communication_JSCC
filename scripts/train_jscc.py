"""Train a SubPipe image-MSE or task-oriented JSCC model."""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from experiment.task_runs import read_yaml, train


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True)
    cli.add_argument("--model", choices=["image", "semantic"], required=True)
    cli.add_argument("--out", help="Use a new run directory")
    args = cli.parse_args()
    config = read_yaml(args.config)
    train(config, args.model, args.out or Path(config["output_root"]) / args.model)


if __name__ == "__main__":
    main()
