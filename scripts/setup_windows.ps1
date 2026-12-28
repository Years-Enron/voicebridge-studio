param(
    [string]$TensorRtRoot = "",
    [ValidateSet("auto", "nvidia", "amd", "intel", "cpu")]
    [string]$GpuVendor = "auto",
    [switch]$WithPython
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$OrtVersion = "1.20.1"
$DmlVersion = "1.15.2"
$OrtDir = Join-Path $RootDir "third_party\onnxruntime"
$OrtInc = Join-Path $OrtDir "include"
$OrtLib = Join-Path $OrtDir "lib"

Write-Host "[SETUP-WIN] Root: $RootDir"

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "cmake not found in PATH. Install CMake >= 3.22 or Visual Studio CMake tools."
}

# 1. Fetch official Microsoft ONNX Runtime DirectML (win-x64) + DirectML.dll
#    Supports ALL common AMD Radeon (RX 5000/6000/7000/9000), NVIDIA (GTX 16xx / RTX 20/30/40/50), and Intel Arc GPUs out of the box!
if (-not (Test-Path (Join-Path $OrtInc "onnxruntime_cxx_api.h")) -or -not (Test-Path (Join-Path $OrtLib "DirectML.dll"))) {
    $ThirdParty = Join-Path $RootDir "third_party"
    New-Item -ItemType Directory -Force -Path $ThirdParty, $OrtInc, $OrtLib | Out-Null

    $OrtNupkg = Join-Path $ThirdParty "ort-dml-$OrtVersion.zip"
    $OrtExtract = Join-Path $ThirdParty "ort-dml-extract"
    Write-Host "[SETUP-WIN] Downloading Microsoft.ML.OnnxRuntime.DirectML $OrtVersion (AMD + NVIDIA + Intel GPU)..."
    Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/$OrtVersion" -OutFile $OrtNupkg -UseBasicParsing
    if (Test-Path $OrtExtract) { Remove-Item -Recurse -Force $OrtExtract }
    Expand-Archive -Path $OrtNupkg -DestinationPath $OrtExtract -Force
    Copy-Item -Force -Recurse (Join-Path $OrtExtract "build\native\include\*") $OrtInc
    Copy-Item -Force (Join-Path $OrtExtract "runtimes\win-x64\native\*") $OrtLib
    Remove-Item -Recurse -Force $OrtExtract, $OrtNupkg

    $DmlNupkg = Join-Path $ThirdParty "directml-$DmlVersion.zip"
    $DmlExtract = Join-Path $ThirdParty "directml-extract"
    Write-Host "[SETUP-WIN] Downloading Microsoft.AI.DirectML $DmlVersion..."
    Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/$DmlVersion" -OutFile $DmlNupkg -UseBasicParsing
    if (Test-Path $DmlExtract) { Remove-Item -Recurse -Force $DmlExtract }
    Expand-Archive -Path $DmlNupkg -DestinationPath $DmlExtract -Force
    Copy-Item -Force (Join-Path $DmlExtract "bin\x64-win\DirectML.dll") (Join-Path $OrtLib "DirectML.dll")
    Remove-Item -Recurse -Force $DmlExtract, $DmlNupkg
    Write-Host "[SETUP-WIN] Installed ONNX Runtime DirectML + DirectML.dll to $OrtDir"
} else {
    Write-Host "[SETUP-WIN] Reusing existing ONNX Runtime DirectML in $OrtDir"
}

# 2. Auto-detect optional NVIDIA TensorRT 10.8+ (for NVIDIA RTX 20/30/40/50 ultra-low-latency FP16)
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
    Write-Host "[SETUP-WIN] Detected NVIDIA TensorRT SDK at $TensorRtRoot -> enabling TensorRT FP16 alongside DirectML."
    $EnableTrt = "ON"
    $CmakeArgs += "-DAVB_ENABLE_TENSORRT=ON"
    $CmakeArgs += "-DTENSORRT_ROOT=$TensorRtRoot"
} else {
    Write-Host "[SETUP-WIN] Building with WASAPI + ONNX Runtime DirectML (AMD + NVIDIA + Intel GPU) + AnimeDSP."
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

    $GpuNames = ""
    try {
        $GpuNames = ((Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join " ").ToLower()
    } catch {}

    $ResolvedVendor = $GpuVendor
    if ($ResolvedVendor -eq "auto") {
        if ($GpuNames -match "nvidia") { $ResolvedVendor = "nvidia" }
        elseif ($GpuNames -match "amd|radeon") { $ResolvedVendor = "amd" }
        elseif ($GpuNames -match "intel|arc|iris") { $ResolvedVendor = "intel" }
        else { $ResolvedVendor = "cpu" }
    }

    if ($ResolvedVendor -eq "nvidia") {
        if ($GpuNames -match "50[6789]0|blackwell") {
            Write-Host "[SETUP-WIN] Detected NVIDIA RTX 50 series -> installing PyTorch CUDA 12.8 (cu128)..."
            & $Pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.7.0" "torchaudio>=2.7.0"
        } else {
            Write-Host "[SETUP-WIN] Detected NVIDIA GPU -> installing PyTorch CUDA 12.4 (cu124, RTX 20/30/40 & GTX 16xx)..."
            & $Pip install --index-url https://download.pytorch.org/whl/cu124 "torch>=2.5.0" "torchaudio>=2.5.0"
        }
        & $Pip install -r (Join-Path $RootDir "python\requirements_rtx5070ti.txt")
    } elseif ($ResolvedVendor -eq "amd") {
        Write-Host "[SETUP-WIN] Detected AMD Radeon GPU -> installing torch-directml + onnxruntime-directml..."
        & $Pip install -r (Join-Path $RootDir "python\requirements_windows_amd.txt")
    } elseif ($ResolvedVendor -eq "intel") {
        Write-Host "[SETUP-WIN] Detected Intel Arc / Core Ultra / Iris GPU -> installing PyTorch XPU + onnxruntime-directml..."
        try {
            & $Pip install --index-url https://download.pytorch.org/whl/xpu "torch>=2.6.0" "torchaudio>=2.6.0"
            & $Pip install "onnxruntime-directml>=1.20.1" "numpy>=1.26.4" "scipy>=1.13.1" "soundfile>=0.12.1" "onnx>=1.17.0" "tqdm>=4.66.4"
        } catch {
            Write-Host "[SETUP-WIN] PyTorch XPU wheel unavailable for this Python version; falling back to DirectML stack..."
            & $Pip install -r (Join-Path $RootDir "python\requirements_windows_amd.txt")
        }
    } else {
        Write-Host "[SETUP-WIN] Installing CPU + DirectML Python stack..."
        & $Pip install -r (Join-Path $RootDir "python\requirements_windows_amd.txt")
    }
    & $Py (Join-Path $RootDir "python\check_env_gpu.py")
}

$HostExe = Join-Path $RootDir "build\Release\avb_host.exe"
Write-Host "[SETUP-WIN] Build complete (DirectML=ON, TensorRT=$EnableTrt). Active WASAPI devices:"
& $HostExe --list-devices
if ($LASTEXITCODE -ne 0) {
    Write-Host "[SETUP-WIN] No active WASAPI device detected (normal on headless CI runners)."
    $global:LASTEXITCODE = 0
}
Write-Host "[SETUP-WIN] Ready! Build native Windows App with: .\scripts\build_app_windows.ps1"
