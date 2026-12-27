"""Train and evaluate the clean SubPipe segmentation reference."""

import argparse

import _bootstrap  # noqa: F401
from experiment.task_runs import diagnose_overfit, read_yaml, train


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True)
    cli.add_argument("--out", help="Use a new run directory")
    cli.add_argument("--overfit-only", action="store_true")
    cli.add_argument("--overfit-steps", type=int, help="Override the diagnostic optimizer step count")
    args = cli.parse_args()
    config = read_yaml(args.config)
    if args.overfit_steps is not None:
        config.setdefault("one_batch_overfit", {})["steps"] = args.overfit_steps
    if args.overfit_only:
        if not args.out:
            cli.error("--overfit-only requires a new --out")
        diagnose_overfit(config, args.out)
        return
    train(config, "clean", args.out or config["output_root"])


if __name__ == "__main__":
    main()
