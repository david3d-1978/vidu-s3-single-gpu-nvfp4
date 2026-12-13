# Windows setup for Vidu-S3 single-GPU NVFP4 inference.
# Creates a conda environment with PyTorch cu130, triton-windows and SageAttention.
# Usage: powershell -File scripts/setup_env.ps1 [-EnvName py314]
param(
    [string]$EnvName = "py314"
)
$ErrorActionPreference = "Stop"

$conda = Get-Command conda -ErrorAction SilentlyContinue
if (-not $conda) {
    $candidate = "$env:USERPROFILE\miniconda3\Scripts\conda.exe"
    if (Test-Path $candidate) { $conda = $candidate } else {
        throw "conda not found. Install Miniconda first: https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe"
    }
}
$py = "$env:USERPROFILE\miniconda3\envs\$EnvName\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "Creating conda env $EnvName (python 3.14)..."
    & $conda create -y -n $EnvName python=3.14
}

Write-Host "Installing PyTorch 2.11.0+cu130..."
& $py -m pip install torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130

Write-Host "Installing triton-windows..."
& $py -m pip install "triton-windows==3.7.1.post27"

Write-Host "Installing SageAttention Windows wheel (woct0rdho)..."
& $py -m pip install --no-deps "https://github.com/woct0rdho/SageAttention/releases/download/v2.2.0-windows.post6/sageattention-2.2.0+cu130torch2.10.0andhigher.post6-cp310-abi3-win_amd64.whl"

Write-Host "Installing runtime dependencies..."
& $py -m pip install numpy einops "safetensors>=0.4.3" "huggingface-hub>=0.34,<1.0" "transformers>=4.57.1,<5.0" "pyyaml>=6,<7" "imageio[ffmpeg]>=2.31" "av>=16.1,<19" "pillow>=10,<13" "soundfile>=0.12" httpx "websockets>=14,<16"

$packageDir = Resolve-Path "$PSScriptRoot\.."
Write-Host "Installing vidu_s3_nvfp4 (editable)..."
& $py -m pip install --no-deps -e "$packageDir"

Write-Host ""
Write-Host "Done. Verify with:"
Write-Host "  $py -c ""import torch; print(torch.__version__, torch.cuda.get_device_name(0))"""
