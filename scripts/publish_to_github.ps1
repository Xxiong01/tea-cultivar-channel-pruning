[CmdletBinding()]
param(
    [string]$Repository = "https://github.com/Xxiong01/tea-cultivar-channel-pruning.git",
    [string]$Branch = "main",
    [string]$Message = "Initial reproducibility release"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

function Invoke-Git {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
    & git @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Git command failed: git $($Arguments -join ' ')"
    }
}

Push-Location $ProjectRoot
try {
    # This project is intentionally initialized as a nested repository so that
    # unrelated files in the parent workspace are never staged or uploaded.
    if (-not (Test-Path -LiteralPath ".git")) {
        Invoke-Git init "--initial-branch=$Branch"
    }

    $origin = (& git remote get-url origin 2>$null).Trim()
    if ([string]::IsNullOrWhiteSpace($origin)) {
        Invoke-Git remote add origin $Repository
    }
    elseif ($origin -ne $Repository) {
        throw "The existing origin is '$origin', not the requested repository '$Repository'."
    }

    Invoke-Git add --all
    & git diff --cached --quiet
    if ($LASTEXITCODE -eq 1) {
        Invoke-Git commit -m $Message
    }
    elseif ($LASTEXITCODE -ne 0) {
        throw "Unable to inspect staged changes."
    }
    elseif (-not (& git rev-parse --verify HEAD 2>$null)) {
        throw "No files are staged and the repository has no commit to push."
    }

    Invoke-Git push -u origin $Branch
    Write-Host "Published successfully: https://github.com/Xxiong01/tea-cultivar-channel-pruning"
}
finally {
    Pop-Location
}
