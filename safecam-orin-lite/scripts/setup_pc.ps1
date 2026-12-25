# From the project folder, run .\scripts\setup_pc.ps1 with PowerShell and uv installed.
$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot)
try {
    $py = Join-Path (Split-Path $PSScriptRoot) "..\.venv\Scripts\python.exe"
    $env:UV_HTTP_TIMEOUT = "3600"
    $env:PYTHONUTF8 = "1"
    if (-not (Test-Path -LiteralPath $py)) {
        uv venv --python 3.11 ..\.venv
        if ($LASTEXITCODE) { throw "Cannot create .venv" }
    }
    uv pip install --python $py --index-strategy unsafe-best-match -r requirements.txt
    if ($LASTEXITCODE) { throw "Dependencies failed" }
    uv pip check --python $py
    if ($LASTEXITCODE) { throw "Dependency mismatch" }
    & $py -m src.ops.lab
    if ($LASTEXITCODE) { throw "CUDA check failed" }
    & $py -m src.ops.assets
    if ($LASTEXITCODE) { throw "Model check failed" }
} finally {
    Pop-Location
}
