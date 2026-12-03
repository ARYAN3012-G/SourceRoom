$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$tunnelPath = Join-Path $PSScriptRoot '.tools/cloudflared.exe'
if (-not (Test-Path $pythonPath)) { throw 'Install dependencies first; see README.md.' }
if (-not (Test-Path $tunnelPath)) { throw 'Download cloudflared into .tools/cloudflared.exe; see README.md.' }
New-Item -ItemType Directory -Force -Path '.runtime' | Out-Null
$env:COOKIE_SECURE = 'true'
$env:MODEL_DEVICE = 'cuda'
$env:GEMINI_MODEL = 'gemini-3.5-flash-lite'
$env:WARM_MODELS = 'true'
# Explicit environment settings take precedence over .env.
$serverProcess = Start-Process -FilePath $pythonPath -ArgumentList '-m','uvicorn','src.main:app','--host','127.0.0.1','--port','8000','--workers','1','--no-proxy-headers' -WindowStyle Hidden -PassThru -RedirectStandardOutput '.runtime/server.out.log' -RedirectStandardError '.runtime/server.err.log'
try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        if ($serverProcess.HasExited) { throw 'Server exited. Check .runtime/server.err.log. Port 8000 may already be in use.' }
        try { $null = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/health' -UseBasicParsing; $ready = $true; break } catch { Start-Sleep -Seconds 1 }
    }
    if (-not $ready) { throw 'Server did not become ready.' }
    Write-Host 'Keep this terminal and laptop running. Share the HTTPS URL printed below. Ctrl+C ends the demo.'
    & $tunnelPath tunnel --url http://127.0.0.1:8000 --protocol http2 --no-autoupdate
} finally {
    if (-not $serverProcess.HasExited) { Stop-Process -Id $serverProcess.Id }
}
