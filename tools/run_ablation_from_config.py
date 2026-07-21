#!/usr/bin/env python3
"""Run the 0.2 pruning ablation from a portable YAML configuration."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a reproducible pruning ablation")
    parser.add_argument("--config", type=Path, required=True, help="YAML experiment configuration")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without running it")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    dataset = config["dataset"]
    model = config["model"]
    experiment = config["experiment"]
    finetuning = config["finetuning"]
    data_root = dataset.get("root") or os.environ.get("TEA3_DATA_ROOT")
    if not data_root:
        parser.error("Set dataset.root in YAML or the TEA3_DATA_ROOT environment variable.")

    output_dir = ROOT / experiment["output_dir"]
    command = [
        sys.executable,
        str(ROOT / "experiments" / "channel_pruning" / "run_channel_ablation.py"),
        "--checkpoint", str(ROOT / model["baseline_checkpoint"]),
        "--scores-dir", str(ROOT / model["importance_scores_dir"]),
        "--output-dir", str(output_dir),
        "--pruning-ratio", str(experiment["pruning_ratio"]),
        "--finetune-epochs", str(finetuning["epochs"]),
        "--batch-size", str(finetuning["batch_size"]),
        "--workers", str(finetuning["workers"]),
        "--lr", str(finetuning["learning_rate"]),
        "--seed", str(experiment["seed"]),
        "--device", str(experiment["device"]),
        "--timing-batches", str(finetuning["timing_batches"]),
        "--variants", *experiment["variants"],
        "--save-models",
    ]
    if finetuning.get("validate_every_epoch", False):
        command.append("--validate-every-epoch")

    print("Command:\n", " ".join(command))
    if args.dry_run:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, output_dir / "reproducibility_config.yaml")
    environment = os.environ.copy()
    environment["TEA3_DATA_ROOT"] = str(data_root)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
