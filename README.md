# Tea cultivar classification and channel-pruning experiments

This repository contains the code for 10-class tea-cultivar classification
with a MobileNetV3-Large baseline and channel-importance structured pruning.
The main reviewer entry point is the 0.20 pruning-ratio ablation configured in
`configs/ablation_pruning_ratio_0.20.yaml`.

## Repository layout

```text
.
|-- src/tea_cultivar/                 # Python package: data, models, training, utilities
|-- experiments/channel_pruning/      # Structured-pruning and ablation entry point
|-- configs/                          # Versioned YAML experiment configurations
|-- scripts/                          # PowerShell launch scripts for Windows + Conda
|-- tools/                            # Configuration-driven reproducibility utilities
|-- checkpoints/                      # Baseline checkpoint and checkpoint documentation
|-- artifacts/importance_scores/      # Versioned precomputed channel-importance scores
|-- data/                             # Dataset contract only; images are not versioned
|-- results/                          # Generated metrics, logs and recovered checkpoints
|-- environment.yml                   # Reproducible Conda environment
|-- requirements.txt                  # Pip dependencies excluding PyTorch/CUDA
`-- REPRODUCIBILITY.md                # Protocol, metrics and limitations
```

The legacy `adaptive-pruning/` folder is retained unchanged for traceability;
it is not used by the documented reproduction commands.

## Environment setup

The reference environment is Python 3.9.23, PyTorch 1.13.1, torchvision
0.14.1 and CUDA 11.7.

```powershell
conda env create -f environment.yml
conda activate tea_youhua
```

If a matching CUDA build is unavailable, install a compatible PyTorch build
first, then install `requirements.txt`.

## Dataset setup

The image dataset is supplied separately. Its required layout is documented in
[data/README.md](data/README.md). Set its root before launching an experiment:

```powershell
$env:TEA3_DATA_ROOT = "D:\path\to\tea-dataset"
```

The dataset root must contain `train/`, `val/`, and `test/`. The packaged
baseline checkpoint and importance-score artifact are already referenced by the
ablation configuration.

## Train the baseline

```powershell
./scripts/train_baseline_mobilenetv3_large.ps1 -DataRoot "D:\path\to\tea-dataset"
```

This command uses MobileNetV3-Large, 448-pixel inputs, batch size 16, and 25
epochs. Outputs are written below `results/generated/baseline_mobilenetv3/`.

## Run the 0.20 pruning ablation

Inspect the resolved command before a long run:

```powershell
$env:TEA3_DATA_ROOT = "D:\path\to\tea-dataset"
conda run -n tea_youhua python tools/run_ablation_from_config.py `
  --config configs/ablation_pruning_ratio_0.20.yaml --dry-run
```

Run the configured experiment:

```powershell
./scripts/run_pruning_ablation.ps1 -DataRoot "D:\path\to\tea-dataset"
```

The runner snapshots its configuration, records validation metrics each epoch,
and saves the best checkpoint by validation Top-1.

## Reporting convention

Use the same input size, FLOPs tool, and counting convention for every model
in a comparison table. Do not combine historical THOP MAC counts with values
reported as `2 x MACs` without recomputing them.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the full protocol and known
limitations.
