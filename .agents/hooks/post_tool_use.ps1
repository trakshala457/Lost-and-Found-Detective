$ErrorActionPreference = 'SilentlyContinue'
$raw = [Console]::In.ReadToEnd()
$workDir = $null

if (-not [string]::IsNullOrWhiteSpace($raw)) {
    try {
        $payload = $raw | ConvertFrom-Json
        if ($payload.cwd -and (Test-Path $payload.cwd)) {
            $workDir = [string]$payload.cwd
        } elseif ($payload.workspacePaths -and $payload.workspacePaths.Count -gt 0 -and (Test-Path $payload.workspacePaths[0])) {
            $workDir = [string]$payload.workspacePaths[0]
        }
    } catch {
        $workDir = $null
    }
}

if (-not $workDir) {
    $workDir = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
}

Push-Location $workDir
try {
    $ruffCmd = Get-Command ruff -ErrorAction SilentlyContinue
    if ($ruffCmd) {
        & $ruffCmd.Source check . --fix *> $null
    } elseif (Test-Path (Join-Path $workDir 'backend\.venv\Scripts\ruff.exe')) {
        & (Join-Path $workDir 'backend\.venv\Scripts\ruff.exe') check . --fix *> $null
    } elseif (Test-Path (Join-Path $workDir '.venv\Scripts\ruff.exe')) {
        & (Join-Path $workDir '.venv\Scripts\ruff.exe') check . --fix *> $null
    }
} finally {
    Pop-Location
}

Write-Output '{}'
exit 0
