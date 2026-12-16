param([ValidateRange(1, 65535)][int]$Port = 8501)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    foreach ($path in @("app.py", "requirements.txt", "generate_keys.ps1")) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing required file $path" }
    }
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) { throw "Python 3.11 or later must be available on PATH." }
    & $python.Source -c "import sys; sys.exit(sys.version_info < (3, 11))"
    if ($LASTEXITCODE -ne 0) { throw "PredictIQ needs Python 3.11 or later." }
    $runtime = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
    if (-not (Test-Path -LiteralPath $runtime -PathType Leaf)) {
        & $python.Source -m venv --without-pip .venv
        if ($LASTEXITCODE -ne 0) { throw "Could not create .venv." }
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $hashBytes = $sha.ComputeHash([IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'requirements.txt')))
        $lockHash = [BitConverter]::ToString($hashBytes).Replace('-', '')
    }
    finally { $sha.Dispose() }
    $marker = Join-Path $PSScriptRoot ".venv/requirements.sha256"
    $installedHash = if (Test-Path -LiteralPath $marker) { Get-Content -LiteralPath $marker -Raw }
    try {
        & $runtime -c "import numpy,pandas,sklearn,streamlit,cryptography,pytest" 2>$null
        $dependenciesReady = $LASTEXITCODE -eq 0
    }
    catch { $dependenciesReady = $false }
    if (-not $dependenciesReady -or $installedHash -ne $lockHash) {
        & $python.Source -m pip --python $runtime install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed. Verify PyPI or local wheel access." }
        Set-Content -LiteralPath $marker -Value $lockHash -NoNewline
    }
    if (-not $env:HSS_ENCRYPTION_KEY -and -not $env:HSS_HMAC_SECRET) {
        # One-command demonstration uses new process-only keys. Keep longer-lived keys in an external secret store.
        & ./generate_keys.ps1 -Python $runtime
        $env:PREDICTIQ_EPHEMERAL_KEYS = "1"
    }
    & $runtime -m core.cli samples
    if ($LASTEXITCODE -ne 0) { throw "Sample setup failed. Check the HSS key configuration." }
    & $runtime -m streamlit run app.py --server.port $Port
    if ($LASTEXITCODE -ne 0) { throw "Streamlit exited with code $LASTEXITCODE." }
}
finally {
    Pop-Location
}
