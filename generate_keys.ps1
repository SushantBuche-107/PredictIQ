param([string]$Python = "python")
$generated = & $Python -c "import secrets,base64; print(*(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode() for _ in range(2)), sep=chr(10))"
if ($LASTEXITCODE -ne 0 -or $generated.Count -ne 2) {
    throw "Could not generate HSS keys. Install Python 3.11 or later."
}
$env:HSS_ENCRYPTION_KEY = $generated[0]
$env:HSS_HMAC_SECRET = $generated[1]
Write-Host "Separate HSS keys are set for this PowerShell session."
