# GitHub upload package contents

The `release/tea-cultivar-channel-pruning.zip` archive contains only the files
needed to reproduce the configured baseline and 0.2 pruning ablation:

- core `src/tea_cultivar` dataset/model/training utilities;
- the `experiments/channel_pruning` ablation runner;
- YAML configurations and PowerShell launch scripts;
- reproducibility documentation and dependency manifests;
- `checkpoints/baseline_mobilenetv3_large.pth` baseline checkpoint; and
- `artifacts/importance_scores/importance_scores_progressive.pt` precomputed
  importance scores.

It excludes the image dataset, historical run folders, figures, logs, IDE
settings, and generated outputs. The dataset must be supplied separately via
the `TEA3_DATA_ROOT` environment variable.
