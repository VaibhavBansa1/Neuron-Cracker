# Used by start.bat: if a studio is already running, offer to replace it. Exit code 2 means "keep the one that is running".
param([int]$Port = 8770, [switch]$NoOpen)
$old = Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $old) { exit 0 }
$p = Get-CimInstance Win32_Process -Filter "ProcessId=$($old.OwningProcess)"
if ($p.CommandLine -notmatch 'studio[\\/]server\.py') { Write-Host "Another program is using port ${Port}: $($p.Name). Close it first."; exit 3 }
Write-Host ""
Write-Host "The studio is already running, since $($p.CreationDate.ToString('d MMM HH:mm'))."
Write-Host "Restart it to get the newest version. The text on the page will clear. Your saved runs stay."
$a = Read-Host "Type R and press Enter to restart, or only press Enter to keep it"
if ("$a".Trim() -ne 'r') { if (-not $NoOpen) { Start-Process "http://127.0.0.1:$Port/" }; exit 2 }
$up = Get-CimInstance Win32_Process -Filter "ProcessId=$($p.ParentProcessId)"
Stop-Process -Id $p.ProcessId -Force
if ($up -and $up.CommandLine -match 'studio[\\/]server\.py') { Stop-Process -Id $up.ProcessId -Force -ErrorAction SilentlyContinue }
for ($i = 0; $i -lt 40; $i++) { if (-not (Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) { exit 0 }; Start-Sleep -Milliseconds 250 }
Write-Host "The old studio did not stop."; exit 3
