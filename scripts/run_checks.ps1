$ErrorActionPreference = "Stop"

Write-Host "Running ruff..."
.venv\Scripts\ruff.exe check src tests

Write-Host "Running unittest..."
.venv\Scripts\python.exe -m unittest discover -s tests

Write-Host "Checking uv lock..."
$env:UV_CACHE_DIR = ".uv-cache"
uv lock --check

Write-Host "All checks passed."
