<#
.SYNOPSIS
    Runs the full VisionInspect AI end-to-end MLOps pipeline on Windows:
    1. Generate PCB defect dataset
    2. Train YOLO model with MLflow tracking (CUDA auto-detected)
    3. Export to verified ONNX FP32 & INT8
    4. Benchmark PyTorch vs ONNX Runtime (CUDA & CPU)
#>
param(
    [int]$Epochs = 15,
    [int]$Batch = 8,
    [int]$NumTrain = 300,
    [int]$NumVal = 60,
    [int]$NumTest = 40,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"

function Test-HasTrainingDeps([string]$PyExe) {
    try {
        & $PyExe -c "import torch, ultralytics, onnxruntime" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

if (-not $Python) {
    $candidates = @()
    if ($env:VIRTUAL_ENV) {
        $candidates += (Join-Path $env:VIRTUAL_ENV "Scripts\python.exe")
    }
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy) { $candidates += $cmdPy.Source }
    $candidates += ".\.venv\Scripts\python.exe"

    foreach ($cand in ($candidates | Select-Object -Unique)) {
        if ((Test-Path $cand) -and (Test-HasTrainingDeps $cand)) {
            $Python = $cand
            break
        }
    }
}

if (-not $Python) {
    Write-Error "Could not find a Python interpreter with torch, ultralytics, and onnxruntime installed. Activate your environment or pass -Python path\to\python.exe."
    exit 1
}

Write-Host "Using Python: $Python" -ForegroundColor DarkGray

Write-Host "`n=== [1/4] Generating PCB Defect Dataset ===" -ForegroundColor Cyan
& $Python -m vision_inspect.data.generate_pcb_dataset --num-train $NumTrain --num-val $NumVal --num-test $NumTest
if ($LASTEXITCODE -ne 0) { Write-Error "Stage 1 (Dataset Generation) failed."; exit $LASTEXITCODE }

Write-Host "`n=== [2/4] Training YOLO Model (MLflow Enabled) ===" -ForegroundColor Cyan
& $Python -m vision_inspect.training.train --epochs $Epochs --batch $Batch
if ($LASTEXITCODE -ne 0) { Write-Error "Stage 2 (Model Training) failed."; exit $LASTEXITCODE }

Write-Host "`n=== [3/4] Exporting Verified ONNX FP32 + INT8 ===" -ForegroundColor Cyan
& $Python -m vision_inspect.optimization.export_onnx
if ($LASTEXITCODE -ne 0) { Write-Error "Stage 3 (ONNX Export) failed."; exit $LASTEXITCODE }

Write-Host "`n=== [4/4] Running Hardware Benchmark Suite ===" -ForegroundColor Cyan
& $Python -m vision_inspect.optimization.benchmark --iterations 40
if ($LASTEXITCODE -ne 0) { Write-Error "Stage 4 (Benchmarking) failed."; exit $LASTEXITCODE }

Write-Host "`nPipeline complete! Start the API server with:" -ForegroundColor Green
Write-Host "  $Python -m uvicorn vision_inspect.api.main:app --host 127.0.0.1 --port 8000" -ForegroundColor Yellow
