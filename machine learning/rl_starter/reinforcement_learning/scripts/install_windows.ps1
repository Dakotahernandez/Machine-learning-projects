# Pass -TorchIndex to pick another build, for example https://download.pytorch.org/whl/cpu
param([string]$TorchIndex = "https://download.pytorch.org/whl/cu128")

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

if (-Not (Test-Path -Path ".venv")) {
  if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3 -m venv .venv
  } else {
    Write-Host "Warning: 'py' launcher not found. Using default python on PATH."
    python -m venv .venv
  }
  if ($LASTEXITCODE -ne 0) { throw "Could not create .venv. Is Python 3.10 or newer installed?" }
}

. .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install torch --index-url $TorchIndex
if ($LASTEXITCODE -ne 0) { throw "Installing PyTorch from $TorchIndex failed." }
python -m pip install -r .\requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Installing requirements.txt failed." }
