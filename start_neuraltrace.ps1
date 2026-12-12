# Launch NeuralTrace Backend (FastAPI) and Frontend (Vite) in separate PowerShell windows
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendCmd = "Set-Location '$root\backend'; .\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000"
$frontendCmd = "Set-Location '$root\frontend'; npm run dev"

Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCmd
Start-Process powershell -ArgumentList "-NoExit", "-Command", $frontendCmd

Write-Host "NeuralTrace starting..."
Write-Host "  Backend API:  http://127.0.0.1:8000/docs"
Write-Host "  Frontend UI:  http://127.0.0.1:5173"
