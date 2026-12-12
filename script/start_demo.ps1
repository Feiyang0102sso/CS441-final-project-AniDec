param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Missing .venv. See LOCAL_DEMO.md.' }
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot '.local_demo') | Out-Null
$infoFile = Join-Path $PSScriptRoot '.local_demo\server_info.json'
function Get-DemoUrl {
    if (-not (Test-Path -LiteralPath $infoFile)) { return $null }
    try {
        $info = Get-Content -Raw -LiteralPath $infoFile | ConvertFrom-Json
        $null = Get-Process -Id $info.pid -ErrorAction Stop
        $configResponse = Invoke-WebRequest -UseBasicParsing -Uri ($info.url.TrimEnd('/') + '/config') -TimeoutSec 2
        if ($configResponse.StatusCode -eq 200 -and $configResponse.Content -like '*AniDet demo*') { return $info.url }
    } catch { return $null }
    return $null
}
$demoUrl = Get-DemoUrl
if (-not $demoUrl) {
    $outLog = Join-Path $PSScriptRoot '.local_demo\server.stdout.log'
    $errLog = Join-Path $PSScriptRoot '.local_demo\server.stderr.log'
    $demoProcess = Start-Process -FilePath $pythonExe -ArgumentList '-u', 'script\serve_demo.py' `
        -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog
    for ($attempt = 0; $attempt -lt 180; $attempt++) {
        Start-Sleep -Seconds 1
        $demoProcess.Refresh()
        if ($demoProcess.HasExited) { throw "Startup failed. Read $errLog" }
        $demoUrl = Get-DemoUrl
        if ($demoUrl) { break }
    }
    if (-not $demoUrl) { throw "Startup timed out. Read $errLog" }
}
Write-Output "AniDet: $demoUrl"
if (-not $NoBrowser) { Start-Process $demoUrl }
