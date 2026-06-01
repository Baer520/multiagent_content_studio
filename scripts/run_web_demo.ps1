param(
    [int]$Port = 8000,
    [string]$HostAddress = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

Write-Host "Starting Agentic RAG Content Studio Web Demo..."
Write-Host "Host: $HostAddress"
Write-Host "Port: $Port"

$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m studio.web.main --host $HostAddress --port $Port
