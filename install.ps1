# Local AI-text detector installer (ai-detect + HTML report with highlighting).
# Run from the folder with this script:
#   powershell -ExecutionPolicy Bypass -File .\install.ps1
# Needs: Python 3.10-3.12 in PATH. Git is optional (zip fallback).
# NOTE: this file is ASCII-only on purpose (Windows PowerShell 5.1 misreads UTF-8 without BOM).
$ErrorActionPreference = "Stop"

$Root  = Join-Path $env:USERPROFILE "ai-detect-local"
$Venv  = Join-Path $Root "venv"
$Repo  = Join-Path $Root "ai-detect"
$Model = "desklib/ai-text-detector-v1.01"
$Here  = Split-Path -Parent $MyInvocation.MyCommand.Path

New-Item -ItemType Directory -Force -Path $Root | Out-Null

# 1. Python
if (Get-Command py -ErrorAction SilentlyContinue) { $PyExe = "py"; $PyArgs = @("-3") }
elseif (Get-Command python -ErrorAction SilentlyContinue) { $PyExe = "python"; $PyArgs = @() }
else { throw "Python not found. Install Python 3.10-3.12 from python.org (tick 'Add to PATH')." }
& $PyExe @PyArgs --version

# 2. venv
if (-not (Test-Path $Venv)) { & $PyExe @PyArgs -m venv $Venv }
$Pip = Join-Path $Venv "Scripts\pip.exe"
$Python = Join-Path $Venv "Scripts\python.exe"
& $Python -m pip install --upgrade pip

# 3. PyTorch: CUDA build if an NVIDIA GPU is present, otherwise the (much smaller) CPU build
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "NVIDIA GPU detected - installing CUDA build of torch."
    & $Pip install torch --index-url https://download.pytorch.org/whl/cu124
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "CUDA build failed, installing CPU torch."
        & $Pip install torch --index-url https://download.pytorch.org/whl/cpu
    }
} else {
    Write-Host "No NVIDIA GPU detected - installing CPU build of torch (script will run on CPU)."
    & $Pip install torch --index-url https://download.pytorch.org/whl/cpu
}

# 4. ai-detect repository
if (-not (Test-Path $Repo)) {
    if (Get-Command git -ErrorAction SilentlyContinue) {
        git clone https://github.com/houtini-ai/ai-detect $Repo
    } else {
        $zip = Join-Path $Root "ai-detect.zip"
        Invoke-WebRequest "https://github.com/houtini-ai/ai-detect/archive/refs/heads/main.zip" -OutFile $zip
        Expand-Archive $zip -DestinationPath $Root -Force
        Rename-Item (Join-Path $Root "ai-detect-main") $Repo
        Remove-Item $zip
    }
}
& $Pip install $Repo
& $Pip install python-docx

# 5. Report script
Copy-Item (Join-Path $Here "ai_report.py") (Join-Path $Root "ai_report.py") -Force

# 6. Download the model now (the only network use; later runs are offline)
Write-Host "Downloading model $Model (~1.7 GB)..."
& $Python -c "from huggingface_hub import snapshot_download; snapshot_download('$Model'); print('model OK')"

# 7. Launcher
$cmd = "@echo off`r`nset HF_HUB_OFFLINE=1`r`nset PYTHONUTF8=1`r`n`"$Python`" `"$Root\ai_report.py`" %*`r`n"
Set-Content -Path (Join-Path $Root "aireport.cmd") -Value $cmd -Encoding ASCII

# 8. CUDA check
& $Python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

Write-Host ""
Write-Host "Done. Usage:"
Write-Host "  $Root\aireport.cmd C:\path\work.docx --skip-quotes"
Write-Host "  $Venv\Scripts\ai-detect.exe --file C:\path\work.txt"
