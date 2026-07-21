# Reproducibility protocol

## Scope

The main reproducible experiment is the 10-class tea-cultivar classification
task with a MobileNetV3-Large baseline and 0.2 channel-pruning ratio. The
configured methods are `l1`, `l1_bio`, and `l1_bio_se`.

## Fixed experimental conditions

| Item | Setting |
|---|---|
| Input size | 448 × 448 |
| Number of cultivar classes | 10 |
| Split directories | `train/`, `val/`, `test/` |
| Pruning ratio | 0.2 |
| Random seed | 42 |
| Fine-tuning optimizer | AdamW |
| Fine-tuning learning rate | 1e-4 |
| Fine-tuning batch size | 16 |
| Fine-tuning epochs | 25 |
| Validation model selection | Highest validation Top-1 |

The exact runnable values are versioned in `configs/ablation_pruning_ratio_0.20.yaml`.

## Required inputs

1. The image dataset, whose root is supplied by `TEA3_DATA_ROOT`.
2. A baseline MobileNetV3-Large checkpoint.
3. Precomputed importance scores in the configured score directory.

Neither the raw data nor large checkpoints are included in Git. Before public
release, provide an archival location, licence, and checksum for each required
file. Record the dataset split generation procedure if the original split lists
cannot be released directly.

## Commands

```powershell
conda env create -f environment.yml
conda activate tea_youhua
$env:TEA3_DATA_ROOT = "D:\path\to\tea-dataset"
python tools/run_ablation_from_config.py --config configs/ablation_pruning_ratio_0.20.yaml
```

The output directory contains:

```text
reproducibility_config.yaml  # immutable copy of the launch configuration
l1_epoch_validation.csv     # train/validation values per epoch
*_epoch_validation.json
best_*_pruned.pth            # selected by validation Top-1
ablation_results.csv         # final evaluation summary
ablation_results.json
```

## Determinism and hardware

The seed is propagated to the pruning runner before data loading. GPU kernels,
cuDNN versions, and multi-process loading can still introduce small numerical
differences. Report the GPU model, CUDA driver/toolkit, PyTorch version, and
the exact commit hash for each final run. For memory-constrained Windows
systems, use `workers: 0` as provided in the configuration.

## Metric definitions

Top-1 and Top-3 are measured on the validation split by the same evaluator.
Parameters are the sum of model parameters. FLOPs must be recomputed for every
row under the same input size and counting convention; do not combine legacy
THOP MAC counts with values reported as `2 × MACs`.

## Historical-result caveat

Some archived `fused` runs were produced by an earlier pruning pipeline. They
are preserved for auditability, but should not be used as the sole causal proof
for the L1 + BIO + SE contribution. The configuration-driven runner is the
recommended path for the final ablation table.
