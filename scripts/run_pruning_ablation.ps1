param(
    [Parameter(Mandatory = $true)]
    [string]$DataRoot,
    [string]$CondaEnvironment = "tea_youhua"
)

$ErrorActionPreference = "Stop"
$env:TEA3_DATA_ROOT = $DataRoot

conda run -n $CondaEnvironment python tools/run_ablation_from_config.py `
    --config configs/ablation_pruning_ratio_0.20.yaml
