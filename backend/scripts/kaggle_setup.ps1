<#
 One-time, beginner-friendly Kaggle sign-in for AquaRecon AI (Windows PowerShell).
 - You paste the token HERE, hidden, in YOUR terminal. Never paste it into a chat or a file in this project.
 - It is saved to %USERPROFILE%\.kaggle\access_token (outside the repository), readable only by your Windows account.
 - It is verified with the official Kaggle API (backend\scripts\kaggle_verify.py); only your Kaggle user name is printed, never the token.
 - A previously stored token is backed up first and restored if the new one is rejected; nothing is deleted because of an internal error.
 Run:  powershell -ExecutionPolicy Bypass -File backend\scripts\kaggle_setup.ps1
 (-FromEnv reads the token from $env:KAGGLE_SETUP_TOKEN instead of prompting; for automated tests only.)
#>
param([switch]$FromEnv)
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$py = Join-Path $root 'backend\.venv\Scripts\python.exe'
$verify = Join-Path $PSScriptRoot 'kaggle_verify.py'
if (-not (Test-Path $py)) { throw "Backend virtual environment not found. Start the website once with: python run_local.py" }
if (-not (Test-Path $verify)) { throw "Missing $verify" }

if ($FromEnv) {
    $token = "$env:KAGGLE_SETUP_TOKEN".Trim()
} else {
    Write-Host ''
    Write-Host 'Step 1. In your browser: kaggle.com -> your profile picture -> Settings -> API -> "Generate New Token".'
    Write-Host '        Also make sure your phone number is verified (Settings -> Phone verification): Kaggle requires it for GPU and internet.'
    Write-Host 'Step 2. Copy the token. Come back here and paste it below. Nothing is displayed while you paste.'
    Write-Host ''
    $secure = Read-Host 'Kaggle API token' -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { $token = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr).Trim() } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
}
if ($token.Length -lt 20) { throw 'That does not look like a Kaggle token (too short). Nothing was saved.' }

$dir = Join-Path $env:USERPROFILE '.kaggle'
New-Item -ItemType Directory -Force $dir | Out-Null
$file = Join-Path $dir 'access_token'
$backup = "$file.previous"
$hadOld = Test-Path $file
if ($hadOld) { Copy-Item $file $backup -Force }
[IO.File]::WriteAllText($file, $token, (New-Object Text.UTF8Encoding($false)))
$token = $null
# restrict to the current Windows user only
icacls $file /inheritance:r /grant:r "$($env:USERNAME):(R,W)" | Out-Null

Write-Host 'Verifying with the official Kaggle API ...'
$ErrorActionPreference = 'Continue'   # Windows PowerShell 5.1 turns native stderr text into a terminating error under 'Stop'
$out = & $py -I $verify 2>&1
$code = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($code -eq 0) {
    if ($hadOld) { Remove-Item $backup -Force -ErrorAction SilentlyContinue }
    $name = ("$out" -replace '^OK ', '').Trim()
    Write-Host "Signed in to Kaggle as: $name" -ForegroundColor Green
    Write-Host "Token stored at: $file"
    Write-Host ''
    Write-Host 'Next:'
    Write-Host '  1) backend\.venv\Scripts\python backend\scripts\kaggle_provision.py            (dry run: uploads nothing)'
    Write-Host '  2) backend\.venv\Scripts\python backend\scripts\kaggle_provision.py --upload   (private dataset, ~650 MB, one time)'
    Write-Host '  3) python run_local.py --gpu kaggle --open'
    exit 0
}
if ($code -eq 42) {
    # Kaggle itself refused the credentials: undo this attempt only (restore the previous token if there was one)
    if ($hadOld) { Move-Item $backup $file -Force; Write-Host 'Kaggle did not accept the new token; your PREVIOUS token was restored.' -ForegroundColor Red }
    else { Remove-Item $file -Force; Write-Host 'Kaggle did not accept the token (wrong, expired, or no internet); nothing was kept.' -ForegroundColor Red }
    Write-Host 'Generate a new token (Settings -> API) and run this script again.'
    exit 1
}
# internal/verification-script error: keep what was saved, do not delete anything
Write-Host "The token was saved to $file but could not be verified because the verification step failed internally (exit $code):" -ForegroundColor Yellow
Write-Host "$out"
Write-Host "Check manually with: backend\.venv\Scripts\python backend\scripts\kaggle_provision.py --status"
if ($hadOld) { Write-Host "Your previous token is kept at $backup" }
exit 3
