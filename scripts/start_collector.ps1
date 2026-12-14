param([int]$Port = 8768)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw '请先在项目目录运行 uv sync --extra capture。' }
$env:PGJ_COLLECTOR_REVISION = 'source'
if (Get-Command git -ErrorAction SilentlyContinue) {
    $revision = git -C $projectRoot rev-parse --short HEAD
    if ($LASTEXITCODE -eq 0) { $env:PGJ_COLLECTOR_REVISION = $revision }
}
$url = "http://127.0.0.1:$Port"
try {
    $existing = Invoke-RestMethod "$url/api/health" -TimeoutSec 2
    if ($existing.mode -eq 'collector-development') {
        Write-Output "采集端已运行 $url，运行版本 $($existing.version)，目录版本 $env:PGJ_COLLECTOR_REVISION"
        exit 0
    }
} catch { }
& $pythonPath -m cat_collector.dependencies
if ($LASTEXITCODE -ne 0) { throw '采集依赖检查失败，请先运行 scripts/install_collector_dependencies.ps1。' }
$collectorData = Join-Path $projectRoot 'data/collector'
New-Item -ItemType Directory -Force -Path $collectorData | Out-Null
$process = Start-Process -FilePath $pythonPath -ArgumentList @('-m','cat_collector.app','--port',"$Port") -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $collectorData "server-$Port.stdout.log") -RedirectStandardError (Join-Path $collectorData "server-$Port.stderr.log") -PassThru
for ($attempt = 0; $attempt -lt 40; $attempt++) {
    if ($process.HasExited) { throw '采集端启动失败，请检查 data/collector 中的日志。' }
    try {
        $ready = Invoke-RestMethod "$url/api/health" -TimeoutSec 2
        if ($ready.mode -eq 'collector-development') {
            @{ process_id=$process.Id; url=$url; started_at=(Get-Date).ToUniversalTime().ToString('o') } | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $collectorData "server-$Port.service.json")
            Write-Output "采集端已启动 $url，版本 $($ready.version)"
            Write-Output '教师维护入口 /maintenance，凭证由设备管理员保管。'
            exit 0
        }
    } catch { }
    Start-Sleep -Milliseconds 200
}
throw '采集端未就绪，请检查 data/collector 中的日志。'
