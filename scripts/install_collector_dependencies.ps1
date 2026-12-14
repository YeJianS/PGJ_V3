$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Missing .venv/Scripts/python.exe' }
Push-Location $projectRoot
try {
    & $pythonPath -m pip --version
    if ($LASTEXITCODE -ne 0) {
        & $pythonPath -m ensurepip --upgrade
        if ($LASTEXITCODE -ne 0) { throw 'Could not initialize pip.' }
    }
    & $pythonPath -m pip install -e '.[capture]'
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed; do not restart yet.' }
    & $pythonPath -m cat_collector.dependencies
    if ($LASTEXITCODE -ne 0) { throw 'Capture dependency check failed.' }
    Write-Output 'Dependencies ready. Finish the current session, then restart the collector.'
} finally { Pop-Location }
