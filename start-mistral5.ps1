# Tuff: Mistral 5 Nano Compact on a Tesla V100, an OpenAI- and Anthropic-compatible server. Windows PowerShell 5.1 or PowerShell 7.
#   .\start-mistral5.ps1                     start (this PC only)
#   .\start-mistral5.ps1 -Context 131072     another context size (1,024 to 1,048,576)
#   .\start-mistral5.ps1 -Lan                also reachable from the local network, with the same key
#   .\start-mistral5.ps1 -Action stop | status | key
param(
    [ValidateSet('start', 'stop', 'status', 'key')][string]$Action = 'start',
    [string]$Pack = "$PSScriptRoot\models\Mistral-5-Nano-Compact.basalt",
    [ValidateRange(1024, 1048576)][int]$Context = 262144,
    [int]$Port = 8099,
    [int]$Gpu = 0,
    [switch]$Lan
)
$ErrorActionPreference = 'Stop'
$python  = "$PSScriptRoot\.venv\Scripts\python.exe"
$engine  = "$PSScriptRoot\bin\basalt.exe"
$keyFile = "$PSScriptRoot\api-key.txt"          # made at the first start; .gitignore keeps it out of the repository
$logDir  = "$PSScriptRoot\logs"
$alias   = 'mistral-5-nano'

function Get-Health { try { Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 5 } catch { $null } }
function Get-Ours {   # this folder's server and its engine only
    @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match '^(basalt|python)' -and $_.CommandLine -and $_.CommandLine.Contains($engine) })
}
function Stop-Ours {
    foreach ($p in Get-Ours) { Stop-Process -Id $p.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue }
    for ($i = 0; $i -lt 30 -and @(Get-Ours).Count; $i++) { Start-Sleep 1 }
}

switch ($Action) {
    'stop' {
        if (-not @(Get-Ours).Count) { Write-Host 'Not running.'; exit 0 }
        Stop-Ours
        if (@(Get-Ours).Count) { Write-Host 'Could not stop it.'; exit 1 }
        Write-Host 'Stopped.'; exit 0
    }
    'status' {
        if (-not @(Get-Ours).Count) { Write-Host 'Not running.'; exit 0 }
        $h = Get-Health
        if ($h) { $h | Format-List status, model, max_context, loaded | Out-Host } else { Write-Host "Running, but not answering on port $Port." }
        exit 0
    }
    'key' { if (Test-Path -LiteralPath $keyFile) { Get-Content -LiteralPath $keyFile -TotalCount 1 } else { Write-Host 'No key yet: it is made at the first start.' }; exit 0 }
}

if (-not (Test-Path -LiteralPath $engine)) { Write-Host "Missing $engine : run build-windows.cmd first."; exit 1 }
if (-not (Test-Path -LiteralPath $python)) { Write-Host "Missing $python : run 'uv sync --python 3.14' in this folder first."; exit 1 }
if (-not (Test-Path -LiteralPath $Pack)) { Write-Host "Missing model file $Pack : see GUIDE.md, part 2, or give its place with -Pack."; exit 1 }
$Pack = (Resolve-Path -LiteralPath $Pack).ProviderPath
if (@(Get-Ours).Count) { Write-Host 'Already running. Use -Action status or -Action stop.'; exit 1 }
if (@(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.LocalPort -eq $Port }).Count) { Write-Host "Port $Port is in use by another program: choose another with -Port."; exit 1 }

# With a 32 GB card: the experts that do not fit on it, plus what the system needs, measured with 32,768 and 1,048,576 tokens
$need = 15.5 + ($Context - 32768) * 5.4 / 1MB
$free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
if ($free -lt $need) { Write-Host ("Note: context {0:n0} wants about {1:n1} GiB of free RAM and {2:n1} GiB is free. What does not fit is read from the drive, which is slower." -f $Context, $need, $free) }

New-Item -ItemType Directory -Force $logDir | Out-Null
if (-not (Test-Path -LiteralPath $keyFile)) {
    $bytes = New-Object byte[] 24; $rng = [Security.Cryptography.RandomNumberGenerator]::Create(); $rng.GetBytes($bytes); $rng.Dispose()
    [IO.File]::WriteAllText($keyFile, 'sk-local-' + (($bytes | ForEach-Object { $_.ToString('x2') }) -join ''))
}
foreach ($n in 'server.log', 'server.err') { if (Test-Path "$logDir\$n") { Move-Item -Force "$logDir\$n" "$logDir\$n.previous" } }
$bind = '127.0.0.1'; if ($Lan) { $bind = '0.0.0.0' }
$a = @('-u', '-m', 'serve.server', '--host', $bind, '--port', "$Port", '--alias', $alias, '--reasoning-effort', 'high', '--fit-max-tokens', '--api-key-file', "`"$keyFile`"",
       '--gpu', "$Gpu", '--max-running', '1', '--max-context', "$Context", '--model', "`"$Pack`"", '--engine-bin', "`"$engine`"", '--grammar', '--vision', 'off', '--kv', 'int8', '--spec', '0')
Write-Host ("Tuff: starting Mistral 5 Nano Compact, context {0:n0}..." -f $Context)
$p = Start-Process $python -ArgumentList $a -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput "$logDir\server.log" -RedirectStandardError "$logDir\server.err"
$null = $p.Handle; $t = [Diagnostics.Stopwatch]::StartNew(); $h = $null
while ($t.Elapsed.TotalSeconds -lt 600 -and -not $p.HasExited) { Start-Sleep 1; $h = Get-Health; if ($h -and $h.loaded) { break } }
if (-not ($h -and $h.loaded)) {
    Write-Host 'It did not start. Last log lines:'
    Get-Content "$logDir\server.log", "$logDir\server.err" -Tail 12 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
    Stop-Ours; exit 1
}
Write-Host ("Ready after {0:n0} s, context {1:n0}." -f $t.Elapsed.TotalSeconds, [int]$h.max_context)
Write-Host "API:   http://127.0.0.1:$Port/v1    model: $alias"
if ($Lan) { Write-Host "LAN:   http://<this PC's address>:$Port/v1 (Windows Firewall may ask for permission)" }
Write-Host 'Key:   .\start-mistral5.ps1 -Action key'
Write-Host 'Stop:  .\start-mistral5.ps1 -Action stop'
exit 0
