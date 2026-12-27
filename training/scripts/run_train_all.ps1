<#
.SYNOPSIS
  Unattended end-to-end training & ONNX export chain for ChildWatch (Full Config A).
  Runs: extract_pose_cache -> train_2a_dyadgcn -> train_2b_videomae_small --resume
        -> train_fusion -> export_jetson_onnx -> sync_project_state --stamp.
  Logs everything to runtime/train_run.log.
#>

param(
    [int]$Epochs2A = 30,
    [int]$Epochs2B = 15,
    [int]$HnmEpochs = 5,
    [int]$Batch2B = 4,
    [int]$GradAccum2B = 4
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    $Py = "python"
}

$env:HF_HOME = Join-Path $RepoRoot ".cache\huggingface"
$env:TORCH_HOME = Join-Path $RepoRoot ".cache\torch"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

$RuntimeDir = Join-Path $RepoRoot "runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
$LogFile = Join-Path $RuntimeDir "train_run.log"

function Run-Step {
    param([string]$Label, [string[]]$CmdArgs)
    $ts = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    $header = "====================================================================`n[$ts] START: $Label`nCMD: $Py $($CmdArgs -join ' ')`n===================================================================="
    $header | Tee-Object -FilePath $LogFile -Append
    & $Py @CmdArgs 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        "[$ts] FAILED ($LASTEXITCODE): $Label" | Tee-Object -FilePath $LogFile -Append
        exit $LASTEXITCODE
    }
    "[$ts] DONE (0): $Label" | Tee-Object -FilePath $LogFile -Append
}

Set-Location $RepoRoot
Run-Step "1/6 Extract Pose Cache" @("training/scripts/extract_pose_cache.py")
Run-Step "2/6 Train Tier 2A DyadGCN-Lite" @("training/scripts/train_2a_dyadgcn.py", "--epochs", "$Epochs2A")
Run-Step "3/6 Train Tier 2B VideoMAE-v2-Small + HNM" @(
    "training/scripts/train_2b_videomae_small.py",
    "--epochs", "$Epochs2B",
    "--hnm-epochs", "$HnmEpochs",
    "--batch-size", "$Batch2B",
    "--grad-accum", "$GradAccum2B",
    "--resume"
)
Run-Step "4/6 Fit Occlusion-Gated Fusion & Benchmark" @("training/scripts/train_fusion.py")
Run-Step "5/6 Export 4 Jetson ONNX & Parity Audit" @("training/scripts/export_jetson_onnx.py")
Run-Step "6/6 Sync Project State SSOT" @(".agents/skills/project-sync-keeper/scripts/sync_project_state.py", "--stamp")

"ALL STEPS COMPLETED SUCCESSFULLY." | Tee-Object -FilePath $LogFile -Append
