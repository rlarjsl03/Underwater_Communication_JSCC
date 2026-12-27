"""Train clean and reconstruction baselines on the audited SubPipe split."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import _bootstrap  # noqa: F401
from experiment.task_runs import dataset_identity, read_yaml, write_yaml


def train_seed(output, seed):
    clean = read_yaml("configs/exp0.yaml")
    image = read_yaml("configs/exp1_awgn.yaml")
    image.pop("evaluation", None)
    image.pop("evaluation_output", None)
    settings = clean["dataset"]
    original = dataset_identity(settings)
    review = Path(settings["manifest"]).parent / "stage2"
    reviewed_settings = {**settings, "manifest": (review / "split_manifest.csv").as_posix(),
                         "label_mapping": (review / "label_mapping.json").as_posix()}
    if dataset_identity(reviewed_settings) != original:
        raise ValueError("The reviewed SubPipe split does not match the original experiment")

    run = output / f"seed{seed}"
    run.mkdir(parents=True, exist_ok=False)
    if seed != clean["seed"]:
        clean.pop("one_batch_overfit", None)
    clean.update(dataset=reviewed_settings, seed=seed, output_root=(run / "clean").as_posix())
    image.update(dataset=reviewed_settings, seed=seed, output_root=run.as_posix(),
                 clean_checkpoint=(run / "clean/best.pt").as_posix())
    clean_config, image_config = run / "clean.yaml", run / "image.yaml"
    write_yaml(clean_config, clean)
    write_yaml(image_config, image)
    subprocess.run([sys.executable, "-u", "scripts/train_task.py", "--config", str(clean_config)], check=True)
    subprocess.run([sys.executable, "-u", "scripts/train_jscc.py", "--config", str(image_config), "--model", "image"],
                   check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/stage4"))
    cli.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = cli.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        cli.error("Training seeds must be distinct integers in [0, 2**32)")
    for seed in args.seeds:
        train_seed(args.out, seed)


if __name__ == "__main__":
    main()
