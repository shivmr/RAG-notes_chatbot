# Start both the Python RAG backend (port 8000) and Vite frontend (port 5173)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting RAG backend on http://127.0.0.1:8000 ..."
$backend = Start-Process -FilePath "python" -ArgumentList "backend/server.py --host 127.0.0.1 --port 8000" -WorkingDirectory $root -PassThru -NoNewWindow

Write-Host "Starting frontend on http://127.0.0.1:5173 ..."
$frontend = Start-Process -FilePath "npm.cmd" -ArgumentList "run dev -- --host 127.0.0.1 --port 5173" -WorkingDirectory (Join-Path $root "frontend") -PassThru -NoNewWindow

Write-Host "Press Ctrl+C to stop both servers."
try {
    Wait-Process -Id $backend.Id, $frontend.Id
} finally {
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue }
    if (-not $frontend.HasExited) { Stop-Process -Id $frontend.Id -Force -ErrorAction SilentlyContinue }
}
