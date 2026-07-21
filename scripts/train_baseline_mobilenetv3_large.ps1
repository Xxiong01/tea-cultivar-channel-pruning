param(
    [Parameter(Mandatory = $true)]
    [string]$DataRoot,
    [string]$CondaEnvironment = "tea_youhua"
)

$ErrorActionPreference = "Stop"
$env:TEA3_DATA_ROOT = $DataRoot
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $ProjectRoot "src"

conda run -n $CondaEnvironment python -m tea_cultivar.train `
    --backbone mobilenet_v3_large `
    --batch_size 16 `
    --epochs 25 `
    --lr 0.0003 `
    --weight_decay 0.00001 `
    --num_workers 2 `
    --input_size 448 `
    --augment normal `
    --output_dir results/generated/baseline_mobilenetv3 `
    --log_dir results/generated/baseline_mobilenetv3/logs
