"""Repeat the paired SubPipe experiment for additional training seeds."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import _bootstrap  # noqa: F401
from experiment.task_runs import read_yaml
import yaml


def launch(script, args, run):
    marker = run / "run.json"
    if marker.is_file():
        status = json.loads(marker.read_text(encoding="utf-8"))
        if status.get("exit_code") == 0 and (run / "config_resolved.yaml").is_file():
            print(f"Existing completed run: {run}", flush=True)
            return
    subprocess.run([sys.executable, "-u", f"scripts/{script}", *args], check=True)


def save(config, candidates, name):
    path = candidates / name
    content = yaml.safe_dump(config, sort_keys=False)
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError(f"Configuration differs from existing repetition at {path}")
    path.write_text(content, encoding="utf-8")
    return ["--config", path.as_posix()]


def repeat(seed):
    config = read_yaml("configs/exp0.yaml")
    clean = Path(config["output_root"]) / f"seed{seed}"
    configs = Path("results/repetitions") / config.get("task_architecture", "unet") / f"seed{seed}"
    configs.mkdir(parents=True, exist_ok=True)
    config.pop("one_batch_overfit")
    config.update(seed=seed, output_root=clean.as_posix())
    launch("train_task.py", save(config, configs, "clean.yaml"), clean)
    for filename in ("exp1_awgn.yaml", "exp1_awgn_k512.yaml", "exp1_awgn_k2048.yaml", "exp2_mismatch.yaml"):
        config = read_yaml(Path("configs") / filename)
        root = Path(config["output_root"]) / f"seed{seed}"
        evaluation = root / "evaluation"
        config.update(seed=seed, output_root=root.as_posix(), evaluation_output=evaluation.as_posix(),
                      clean_checkpoint=(clean / "best.pt").as_posix())
        for entry in config["evaluation"]["checkpoints"]:
            original = Path(entry["path"])
            entry["path"] = (original.parent.parent / f"seed{seed}" / original.parent.name / original.name).as_posix()
        invocation = save(config, configs, filename)
        for model in ("image", "semantic"):
            launch("train_jscc.py", [*invocation, "--model", model], root / model)
        launch("evaluate.py", invocation, evaluation)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, default=[43, 44])
    args = cli.parse_args()
    if 42 in args.seeds or len(args.seeds) != len(set(args.seeds)):
        cli.error("Use distinct additional seeds other than the primary seed 42")
    for seed in args.seeds:
        repeat(seed)


if __name__ == "__main__":
    main()
