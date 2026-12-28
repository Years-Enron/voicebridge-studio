param(
    [string]$TensorRtRoot = "",
    [switch]$WithPython
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$OrtVersion = "1.20.1"
$OrtDir = Join-Path $RootDir "third_party\onnxruntime"

Write-Host "[SETUP-WIN] Root: $RootDir"

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "cmake not found in PATH. Install CMake >= 3.22 or Visual Studio CMake tools."
}

# 1. Fetch official Microsoft ONNX Runtime Win-x64 into third_party\onnxruntime
if (-not (Test-Path (Join-Path $OrtDir "include\onnxruntime_cxx_api.h"))) {
    $OrtPkg = "onnxruntime-win-x64-$OrtVersion"
    $OrtUrl = "https://github.com/microsoft/onnxruntime/releases/download/v$OrtVersion/$OrtPkg.zip"
    $ThirdParty = Join-Path $RootDir "third_party"
    $TmpZip = Join-Path $ThirdParty "$OrtPkg.zip"
    New-Item -ItemType Directory -Force -Path $ThirdParty | Out-Null
    Write-Host "[SETUP-WIN] Downloading official ONNX Runtime ($OrtPkg)..."
    Invoke-WebRequest -Uri $OrtUrl -OutFile $TmpZip -UseBasicParsing
    Expand-Archive -Path $TmpZip -DestinationPath $ThirdParty -Force
    if (Test-Path $OrtDir) { Remove-Item -Recurse -Force $OrtDir }
    Move-Item (Join-Path $ThirdParty $OrtPkg) $OrtDir
    Remove-Item -Force $TmpZip
    Write-Host "[SETUP-WIN] Installed ONNX Runtime to $OrtDir"
} else {
    Write-Host "[SETUP-WIN] Reusing existing ONNX Runtime in $OrtDir"
}

# 2. Auto-detect TensorRT 10.8+ (RTX 5070 Ti sm_120) if not explicitly passed
if (-not $TensorRtRoot) {
    if ($env:TENSORRT_ROOT -and (Test-Path $env:TENSORRT_ROOT)) {
        $TensorRtRoot = $env:TENSORRT_ROOT
    } else {
        $Candidates = Get-ChildItem -Path "C:\" -Directory -Filter "TensorRT*" -ErrorAction SilentlyContinue | Sort-Object Name -Descending
        if ($Candidates) {
            $TensorRtRoot = $Candidates[0].FullName
        }
    }
}

$EnableTrt = "OFF"
$CmakeArgs = @(
    "-S", $RootDir,
    "-B", (Join-Path $RootDir "build"),
    "-A", "x64",
    "-DAVB_ENABLE_ONNXRUNTIME=ON",
    "-DONNXRUNTIME_ROOT=$OrtDir"
)

if ($TensorRtRoot -and (Test-Path (Join-Path $TensorRtRoot "include\NvInfer.h"))) {
    Write-Host "[SETUP-WIN] Detected TensorRT SDK at $TensorRtRoot -> enabling RTX 5070 Ti TensorRT backend."
    $EnableTrt = "ON"
    $CmakeArgs += "-DAVB_ENABLE_TENSORRT=ON"
    $CmakeArgs += "-DTENSORRT_ROOT=$TensorRtRoot"
} else {
    Write-Host "[SETUP-WIN] TensorRT SDK not found; building with WASAPI + ONNX Runtime + AnimeDSP (pass -TensorRtRoot to enable TensorRT)."
    $CmakeArgs += "-DAVB_ENABLE_TENSORRT=OFF"
}

Write-Host "[SETUP-WIN] Running CMake configure & Release x64 build..."
& cmake @CmakeArgs
& cmake --build (Join-Path $RootDir "build") --config Release --parallel

if ($WithPython) {
    $VenvDir = Join-Path $RootDir ".venv"
    if (-not (Test-Path $VenvDir)) {
        Write-Host "[SETUP-WIN] Creating project-local Python venv at $VenvDir..."
        & python -m venv $VenvDir
    }
    $Pip = Join-Path $VenvDir "Scripts\pip.exe"
    $Py = Join-Path $VenvDir "Scripts\python.exe"
    & $Pip install --upgrade pip
    Write-Host "[SETUP-WIN] Installing PyTorch >= 2.7 (CUDA 12.8 cu128 for RTX 5070 Ti sm_120)..."
    & $Pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.7.0" "torchaudio>=2.7.0"
    & $Pip install -r (Join-Path $RootDir "python\requirements_rtx5070ti.txt")
    & $Py (Join-Path $RootDir "python\check_env_5070ti.py")
}

$HostExe = Join-Path $RootDir "build\Release\avb_host.exe"
Write-Host "[SETUP-WIN] Build complete (TensorRT=$EnableTrt). Active WASAPI devices:"
& $HostExe --list-devices
if ($LASTEXITCODE -ne 0) {
    Write-Host "[SETUP-WIN] No active WASAPI device detected (normal on headless CI runners)."
    $global:LASTEXITCODE = 0
}
Write-Host "[SETUP-WIN] Ready! Build native Windows App with: .\scripts\build_app_windows.ps1"
