$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$record = Join-Path $PSScriptRoot '.runtime/active-demo.json'
if (-not (Test-Path -LiteralPath $record)) {
    Write-Host 'No recorded demo processes. If demo.ps1 is running, press Ctrl+C in its terminal.'
    exit
}
foreach ($entry in (Get-Content -Raw -LiteralPath $record | ConvertFrom-Json)) {
    $running = Get-Process -Id $entry.id -ErrorAction SilentlyContinue
    if ($running -and $running.StartTime.ToUniversalTime().ToString('o') -eq $entry.started) {
        Stop-Process -Id $running.Id
        Write-Host "Stopped demo process $($running.Id)."
    }
}
