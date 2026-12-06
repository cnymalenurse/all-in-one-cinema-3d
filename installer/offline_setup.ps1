# All In One Cinema 3D Deluxe - OFFLINE install finisher (run by the offline setup.exe after it copied the files).
# Nothing is downloaded: Python, its libraries, ffmpeg and every AI model came with the installer.
# It only: points the program's Python environment at the folder you chose, installs the Microsoft
# Visual C++ runtime from the installer if Windows doesn't have it, gives normal users write access to the
# program folder, and runs the self-test.
param([string]$AppDir = (Split-Path -Parent $PSScriptRoot))

$ErrorActionPreference = "Continue"
$AppDir  = (Resolve-Path -LiteralPath $AppDir).Path.TrimEnd('\')
$LogDir  = Join-Path $AppDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir "install-log.txt"
Set-Content -LiteralPath $LogFile -Value "All In One Cinema 3D Deluxe OFFLINE install log - $(Get-Date)" -Encoding UTF8
function Log($m)  { try { Add-Content -LiteralPath $LogFile -Value "[$(Get-Date -Format s)] $m" -Encoding UTF8 } catch {} }
function Info($m) { Write-Host "  $m" -ForegroundColor Gray; Log $m }
function Good($m) { Write-Host "  $m" -ForegroundColor Green; Log $m }
function Warn($m) { Write-Host "  $m" -ForegroundColor Yellow; Log "WARN $m" }
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

Write-Host "==============================================" -ForegroundColor Magenta
Write-Host "   All In One Cinema 3D Deluxe - finishing the offline install" -ForegroundColor Magenta
Write-Host "   Folder: $AppDir" -ForegroundColor Magenta
Write-Host "==============================================" -ForegroundColor Magenta

# 1. the Python environment remembers where its Python is: point it at the chosen folder
$PyDir = Join-Path $AppDir "python"
$cfg = Join-Path $AppDir "venv\pyvenv.cfg"
if (Test-Path -LiteralPath $cfg) {
    $lines = Get-Content -LiteralPath $cfg -Encoding UTF8
    $out = foreach ($l in $lines) {
        $k = ($l -split "=", 2)[0].Trim().ToLower()
        if ($k -eq "home") { "home = $PyDir" }
        elseif ($k -eq "executable") { "executable = $(Join-Path $PyDir 'python.exe')" }
        elseif ($k -eq "command") { "command = $(Join-Path $PyDir 'python.exe') -m venv $(Join-Path $AppDir 'venv')" }
        else { $l }
    }
    # UTF-8 WITHOUT a byte-order mark - Python cannot read pyvenv.cfg with one
    [IO.File]::WriteAllText($cfg, (($out -join "`r`n") + "`r`n"), (New-Object Text.UTF8Encoding($false)))
    Good "Python environment linked to $PyDir"
} else { Warn "venv\pyvenv.cfg not found - the installer files are incomplete." }

# 2. Microsoft Visual C++ runtime (PyTorch needs it) - from the installer, no download
$vc = Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\X64" -ErrorAction SilentlyContinue
if ($vc -and $vc.Installed -eq 1 -and [int]$vc.Minor -ge 40) { Good "Visual C++ runtime already installed" }
else {
    $vcExe = Join-Path $AppDir "setup\vc_redist.x64.exe"
    if (Test-Path -LiteralPath $vcExe) {
        Info "Installing the Visual C++ runtime..."
        $p = Start-Process -FilePath $vcExe -ArgumentList "/install /quiet /norestart" -Wait -PassThru
        if ($p.ExitCode -in 0, 1638, 3010) { Good "Visual C++ runtime installed" }
        else { Warn "Visual C++ runtime returned $($p.ExitCode) - if the program does not start, run setup\vc_redist.x64.exe" }
    } else { Warn "vc_redist.x64.exe is not in the installer." }
}

# 3. normal (non-admin) users write models, settings, logs and movies here
try { & icacls.exe "$AppDir" /grant "*S-1-5-32-545:(OI)(CI)M" /T /Q *> $null; Good "Folder permissions set" } catch {}

# 4. graphics driver note (the bundled PyTorch is the NVIDIA CUDA build)
$gpus = (Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join " | "
Info "Graphics card: $gpus"
if ($gpus -notmatch "NVIDIA") { Warn "No NVIDIA card found - the program runs, but on the processor (slower)." }

# 5. prepare the colour models for THIS graphics card now (batch copies, TensorRT engines) - no internet,
#    so nothing is built or installed later while colorizing
$vpy0 = Join-Path $AppDir "venv\Scripts\python.exe"
Info "Preparing the colour models for this graphics card (a few minutes)..."
$env:HF_HOME = Join-Path $AppDir "models"
& $vpy0 -u (Join-Path $AppDir "setup\download_models.py") --prepare-only 2>&1 | ForEach-Object { Write-Host "  $_"; Log $_ }
if ($LASTEXITCODE -eq 0) { Good "Colour models ready" } else { Warn "Some colour models will be prepared on first use." }

# 6. self-test (no internet needed)
$vpy = Join-Path $AppDir "venv\Scripts\python.exe"
Info "Testing the installation..."
& $vpy (Join-Path $AppDir "setup\verify.py") 2>&1 | ForEach-Object { Write-Host "  $_"; Log $_ }
if ($LASTEXITCODE -ne 0) {
    Warn "The self-test reported a problem (see above / logs\install-log.txt). The program may still work."
    Start-Sleep 8
    exit 0
}
# 💾 a new install / reinstall (any version): what the program learned before is found in
#    Documents\All In One Cinema 3D Deluxe - Restore and put back - nothing has to be learned again
try {
    $vpyR = Join-Path $AppDir "venv\Scripts\python.exe"
    if (Test-Path $vpyR) {
        Push-Location $AppDir
        & $vpyR -m auto3d.learn_backup --restore 2>&1 | ForEach-Object { Log "learning restore: $_" }
        Pop-Location
    }
} catch { }

Write-Host ""
Write-Host "   All In One Cinema 3D Deluxe is installed and ready - no internet was needed." -ForegroundColor Green
Log "SUCCESS (offline)"
Start-Sleep 2
exit 0
