param(
    [string]$TensorRtRoot = "",
    [ValidateSet("auto", "nvidia", "amd", "intel", "cpu")]
    [string]$GpuVendor = "auto",
    [switch]$WithPython
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

Write-Host "[APP-WIN] Building C++20 avb_host.exe sidecar (WASAPI + ONNX DirectML [AMD/NVIDIA/Intel] + optional TensorRT)..."
$SetupArgs = @{ "GpuVendor" = $GpuVendor }
if ($TensorRtRoot) { $SetupArgs["TensorRtRoot"] = $TensorRtRoot }
if ($WithPython) { $SetupArgs["WithPython"] = $true }
& (Join-Path $RootDir "scripts\setup_windows.ps1") @SetupArgs

if (-not (Get-Command rustc -ErrorAction SilentlyContinue)) {
    throw "rustc/cargo not found. Install Rust from https://rustup.rs"
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "npm not found. Install Node.js LTS from https://nodejs.org"
}

$Triple = (& rustc --print host-tuple).Trim()
$BinDir = Join-Path $RootDir "src-tauri\binaries"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$SidecarDst = Join-Path $BinDir "avb_host-$Triple.exe"
Copy-Item -Force (Join-Path $RootDir "build\Release\avb_host.exe") $SidecarDst
Write-Host "[APP-WIN] Staged sidecar: $SidecarDst"

Push-Location $RootDir
try {
    if (-not (Test-Path (Join-Path $RootDir "node_modules\.bin\tauri.cmd"))) {
        Write-Host "[APP-WIN] Installing @tauri-apps/cli..."
        & npm install
    }
    Write-Host "[APP-WIN] Building native Windows NSIS (.exe) and MSI installers with Tauri v2..."
    & npx tauri build --config src-tauri\tauri.windows.conf.json

    if ($env:TAURI_SIGNING_PRIVATE_KEY) {
        $AppVersion = (Get-Content (Join-Path $RootDir "src-tauri\tauri.conf.json") -Raw | ConvertFrom-Json).version
        $NsisFiles = Get-ChildItem -Path (Join-Path $RootDir "src-tauri\target\release\bundle\nsis\*.exe") -ErrorAction SilentlyContinue
        foreach ($File in $NsisFiles) {
            Write-Host "[APP-WIN] Ed25519-signing NSIS updater binary ($($File.Name), v$AppVersion)..."
            & npx --no-install tauri signer sign --app-version $AppVersion $File.FullName
            if ($LASTEXITCODE -ne 0) { throw "tauri signer sign failed for $($File.FullName)" }
        }
    }
} finally {
    Pop-Location
}

Write-Host "[APP-WIN] Build complete! Check src-tauri\target\release\bundle\nsis and msi."
