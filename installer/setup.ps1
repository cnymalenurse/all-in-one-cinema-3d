# All In One Cinema 3D Deluxe - dependency installer
# Installs: Python 3.12, PyTorch (CUDA for NVIDIA / DirectML for AMD & Intel / CPU),
#           ffmpeg (full build with NVENC/AMF/QSV), Python libraries, and the depth model.
param(
    [string]$AppDir = (Split-Path -Parent $PSScriptRoot),
    [switch]$SkipModel,
    [switch]$Shortcut          # create the desktop + Start Menu icons (used by install.bat)
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # makes Invoke-WebRequest much faster
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# Portable Python (python-build-standalone): unpacked into the app folder - no Windows installer,
# no registry, no conflicts with other Pythons. Official installer is only a fallback.
$PbsApi      = "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest"
$PbsPinned   = "https://github.com/astral-sh/python-build-standalone/releases/download/20261026/cpython-3.12.16%2B20261026-x86_64-pc-windows-msvc-install_only.tar.gz"
$PyVersion   = "3.12.10"
$PyUrl       = "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-amd64.exe"
# ffmpeg mirrors, tried in order (all Windows 64-bit builds with NVENC / AMF / QSV encoders)
$FfmpegUrls  = @(
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.0-latest-win64-gpl-9.0.zip",
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
)
$UA          = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AllInOneCinema3DDeluxe-Installer"
$AppDir      = (Resolve-Path -LiteralPath $AppDir -ErrorAction SilentlyContinue).Path
if (-not $AppDir) { $AppDir = (Split-Path -Parent $PSScriptRoot) }
# every pip install below respects these versions (huggingface_hub < 1.0 for transformers 4.x, ...).
# Passed as -c "<file>" (quoted) - NOT the PIP_CONSTRAINT variable, which pip splits at spaces in the path.
$Constraints = Join-Path $AppDir "auto3d\pip_constraints.txt"
Remove-Item Env:PIP_CONSTRAINT -ErrorAction SilentlyContinue
$AppDir      = $AppDir.TrimEnd('\', '.')
$SetupDir    = Join-Path $AppDir "setup"
$PyDir       = Join-Path $AppDir "python"
$VenvDir     = Join-Path $AppDir "venv"
$FfDir       = Join-Path $AppDir "ffmpeg"
$LogDir      = Join-Path $AppDir "logs"
$LogFile     = Join-Path $LogDir "install-log.txt"
$step = 0; $steps = 8
$VcUrl       = "https://aka.ms/vs/17/release/vc_redist.x64.exe"

# every Python started by this installer writes UTF-8 (emoji in model names crashed the old "charmap" output)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

function Step($msg) {
    $script:step++
    Write-Host ""
    Write-Host "[$script:step/$steps] $msg" -ForegroundColor Cyan
    Log "== $msg"
}
function Log($msg)   { try { Add-Content -LiteralPath $LogFile -Value "[$(Get-Date -Format s)] $msg" -Encoding UTF8 } catch {} }
function Info($msg)  { Write-Host "      $msg" -ForegroundColor Gray; Log $msg }
function Good($msg)  { Write-Host "      $msg" -ForegroundColor Green; Log $msg }
function Warn($msg)  { Write-Host "      $msg" -ForegroundColor Yellow; Log "WARN $msg" }
function Fail($msg) {
    Write-Host ""
    Write-Host "  INSTALL FAILED: $msg" -ForegroundColor Red
    Write-Host "  Full details: $LogFile" -ForegroundColor Red
    Write-Host "  You can run 'Repair All In One Cinema 3D Deluxe components' from the Start Menu to try again." -ForegroundColor Yellow
    Log "FAILED: $msg"
    Read-Host "Press Enter to close"
    exit 1
}
# ---------------------------------------------------------------- never install into a temporary folder
# Double-clicking install.bat INSIDE the zip makes Windows unpack everything into %TEMP%\...zip.xxx - Python would
# be installed there and Windows deletes that folder later ("No Python at ...", "No pyvenv.cfg file").
function Test-TempPlace($p) {
    try {
        $full = [IO.Path]::GetFullPath($p).TrimEnd('\') + '\'
        $tmp  = [IO.Path]::GetFullPath($env:TEMP).TrimEnd('\') + '\'
        if ($full.StartsWith($tmp, [StringComparison]::OrdinalIgnoreCase)) { return $true }
        if ($full -match '\.zip(\.[0-9a-zA-Z]+)?\\' -or $full -match '\\(INetCache|Temporary Internet Files)\\') { return $true }
    } catch {}
    return $false
}
if (Test-TempPlace $AppDir) {
    $dest = Join-Path $env:USERPROFILE "All In One Cinema 3D Deluxe"
    Write-Host ""
    Write-Host "  This copy was started from INSIDE the zip / a temporary folder:" -ForegroundColor Yellow
    Write-Host "    $AppDir" -ForegroundColor Yellow
    Write-Host "  Windows deletes that folder later, so the program would stop working." -ForegroundColor Yellow
    Write-Host "  Copying the program to $dest and installing it there..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    & robocopy "$AppDir" "$dest" /E /R:2 /W:1 /NFL /NDL /NJH /NJS /NP /XD venv python __pycache__ temp | Out-Null
    if ($LASTEXITCODE -ge 8 -or -not (Test-Path -LiteralPath (Join-Path $dest "installer\setup.ps1"))) {
        Write-Host "  Copying failed. Please right-click the zip -> Extract All, then run install.bat from the" -ForegroundColor Red
        Write-Host "  extracted folder." -ForegroundColor Red
        Read-Host "Press Enter to close"
        exit 1
    }
    $more = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $dest "installer\setup.ps1"), "-AppDir", $dest,
              "-Shortcut")
    if ($SkipModel) { $more += "-SkipModel" }
    & powershell @more
    exit $LASTEXITCODE
}

# any unexpected error -> show it and wait instead of the window just disappearing
trap { Fail ("Unexpected error: " + $_.Exception.Message + " (line " + $_.InvocationInfo.ScriptLineNumber + ")") }

# Download with three methods: curl.exe (built into Windows 10/11), Invoke-WebRequest, BITS.
function Download($url, $dest) {
    $name = [Uri]::UnescapeDataString((Split-Path $url -Leaf))
    Info "Downloading $name ..."
    Remove-Item -LiteralPath $dest -Force -ErrorAction SilentlyContinue
    $curl = "$env:SystemRoot\System32\curl.exe"
    for ($i = 1; $i -le 2; $i++) {
        # 1) curl.exe - fast, follows redirects, resumes broken transfers
        if (Test-Path -LiteralPath $curl) {
            $code = Invoke-Cmd "`"$curl`" -L --fail --retry 3 --retry-delay 3 --connect-timeout 30 -A `"$UA`" -C - -o `"$dest`" `"$url`" >> `"$LogFile`" 2>&1"
            if ($code -eq 0 -and (Test-Path -LiteralPath $dest) -and (Get-Item -LiteralPath $dest).Length -gt 1MB) { return $true }
            Log "curl failed (exit $code)"
            # curl does not use Windows proxy settings - try with the system proxy if there is one
            try {
                $proxy = ([System.Net.WebRequest]::GetSystemWebProxy()).GetProxy([Uri]$url)
                if ($proxy -and $proxy.AbsoluteUri -ne $url) {
                    $code = Invoke-Cmd "`"$curl`" -L --fail --retry 2 -x `"$($proxy.AbsoluteUri)`" --proxy-ntlm -U : -A `"$UA`" -o `"$dest`" `"$url`" >> `"$LogFile`" 2>&1"
                    if ($code -eq 0 -and (Get-Item -LiteralPath $dest -ErrorAction SilentlyContinue).Length -gt 1MB) { return $true }
                }
            } catch {}
        }
        # 2) Invoke-WebRequest (uses Windows proxy settings)
        try {
            $wc = New-Object System.Net.WebClient
            $wc.Headers.Add("User-Agent", $UA)
            $wc.Proxy = [System.Net.WebRequest]::GetSystemWebProxy()
            $wc.Proxy.Credentials = [System.Net.CredentialCache]::DefaultNetworkCredentials
            $wc.DownloadFile($url, $dest)
            if ((Get-Item -LiteralPath $dest -ErrorAction SilentlyContinue).Length -gt 1MB) { return $true }
        } catch { Log "WebClient failed: $($_.Exception.Message)" }
        try {
            Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing -UserAgent $UA
            if ((Get-Item -LiteralPath $dest -ErrorAction SilentlyContinue).Length -gt 1MB) { return $true }
        } catch { Log "Invoke-WebRequest failed: $($_.Exception.Message)" }
        # 3) BITS (Windows background transfer service)
        try {
            Import-Module BitsTransfer -ErrorAction Stop
            Start-BitsTransfer -Source $url -Destination $dest -ErrorAction Stop
            if ((Get-Item -LiteralPath $dest -ErrorAction SilentlyContinue).Length -gt 1MB) { return $true }
        } catch { Log "BITS failed: $($_.Exception.Message)" }
        Warn "  download attempt $i failed, retrying..."
        Start-Sleep 5
    }
    return $false
}
# Run a program, send all its output to the log, return its exit code.
# (Uses cmd.exe so stderr text from pip etc. can never stop the script.)
# ProcessStartInfo passes the command line exactly as written (PowerShell 5.1 mangles quotes).
function Invoke-Cmd($cmdLine) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "$env:SystemRoot\System32\cmd.exe"
    $psi.Arguments = "/d /s /c `"$cmdLine`""
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    $proc.WaitForExit()
    return $proc.ExitCode
}
function Run($exe, $argList) {
    if (($argList -match "^-m pip install ") -and $Constraints -and (Test-Path -LiteralPath $Constraints)) {
        $argList = "$argList -c `"$Constraints`""
    }
    Log "> `"$exe`" $argList"
    $code = Invoke-Cmd "`"$exe`" $argList >> `"$LogFile`" 2>&1"
    Log "  exit code $code"
    return $code
}
function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal $id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}
# run a python script from the setup folder, show its output on screen and in the log
function Run-PyScript($py, $script, $title) {
    $out = Join-Path $SetupDir "last-output.txt"
    $code = Invoke-Cmd "`"$py`" `"$script`" > `"$out`" 2>&1"
    $lines = Get-Content -LiteralPath $out -Encoding UTF8 -ErrorAction SilentlyContinue
    foreach ($l in $lines) {
        Log "  $l"
        if ($l -match "^\[FAIL\]") { Write-Host "      $l" -ForegroundColor Red }
        elseif ($l -match "^\[OK\]|  ok$") { Write-Host "      $l" -ForegroundColor Green }
        elseif ($l -notmatch "Warning|warn\(|^\s*$") { Write-Host "      $l" -ForegroundColor Gray }
    }
    return $code
}
# run a python script and show its output LIVE (long downloads: progress appears while it works)
function Run-PyLive($py, $script, $argList) {
    Log "> `"$py`" -u `"$script`" $argList"
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "$env:SystemRoot\System32\cmd.exe"
    $psi.Arguments = "/d /s /c `"`"$py`" -u `"$script`" $argList 2>&1`""
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8"
    $psi.EnvironmentVariables["PYTHONUTF8"] = "1"
    $proc = [System.Diagnostics.Process]::Start($psi)
    while (($l = $proc.StandardOutput.ReadLine()) -ne $null) {
        Log "  $l"
        if ($l -match "failed|not downloaded") { Write-Host "      $l" -ForegroundColor Yellow }
        elseif ($l -match "^\s*ok\b|^Summary" -or $l.Contains([string][char]0x2713)) { Write-Host "      $l" -ForegroundColor Green }
        elseif ($l.StartsWith("===") -or $l.StartsWith([string][char]0x25B6)) { Write-Host "      $l" -ForegroundColor Cyan }
        elseif ($l -notmatch "Warning|warn\(|^\s*$") { Write-Host "      $l" -ForegroundColor Gray }
    }
    $proc.WaitForExit()
    Log "  exit code $($proc.ExitCode)"
    return $proc.ExitCode
}
function New-Shortcut($lnk, $target, $arguments, $workDir, $icon) {
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut($lnk)
    $sc.TargetPath = $target
    $sc.Arguments = $arguments
    $sc.WorkingDirectory = $workDir
    $sc.IconLocation = "$icon,0"
    $sc.Description = "Convert 2D movies to 3D"
    $sc.Save()
}
# Is this a usable Python (3.10-3.12 with tkinter and venv)?
function Test-Python($exe) {
    if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { return $false }
    if ($exe -match "WindowsApps") { return $false }   # Microsoft Store alias, not a real Python
    $code = Run $exe "-c `"import sys, tkinter, venv; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)`""
    return ($code -eq 0)
}

# create the complete folder layout
$Folders = @("auto3d","assets","setup","python","venv","ffmpeg","models","temp","logs","settings","3D Movies")
New-Item -ItemType Directory -Force -Path $AppDir | Out-Null
foreach ($f in $Folders) { New-Item -ItemType Directory -Force -Path (Join-Path $AppDir $f) | Out-Null }
Set-Content -LiteralPath $LogFile -Value "All In One Cinema 3D Deluxe install log - $(Get-Date)"
Log "PowerShell $($PSVersionTable.PSVersion) on $([Environment]::OSVersion.VersionString)"
# let normal (non-admin) users write to the app folder
try { & icacls.exe "$AppDir" /grant "*S-1-5-32-545:(OI)(CI)M" /T /Q *> $null } catch {}

Write-Host "==============================================" -ForegroundColor Magenta
Write-Host "   All In One Cinema 3D Deluxe - installing components" -ForegroundColor Magenta
Write-Host "   Folder: $AppDir" -ForegroundColor Magenta
Write-Host "==============================================" -ForegroundColor Magenta

# ---------------------------------------------------------------- 1. graphics card
Step "Detecting graphics card"
$gpus = (Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join " | "
Info "Found: $gpus"
$vendor = "cpu"
if ($gpus -match "NVIDIA") { $vendor = "nvidia" }
elseif ($gpus -match "AMD|Radeon") { $vendor = "amd" }
elseif ($gpus -match "Intel.*Arc") { $vendor = "intel" }
$cudaTag = "cu126"
if ($gpus -match "RTX\s*50\d\d|RTX PRO|Blackwell") { $cudaTag = "cu128" }   # RTX 50-series needs CUDA 12.8
Good "Using: $vendor"
if ($vendor -eq "nvidia") {
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    $drv = $null
    if ($smi) { try { $drv = (& $smi.Source --query-gpu=driver_version --format=csv,noheader 2>$null | Select-Object -First 1) } catch {} }
    if ($drv) {
        Info "NVIDIA driver: $drv"
        $need = if ($cudaTag -eq "cu128") { 572.0 } else { 528.33 }
        if ([double]($drv.Trim().Split(".")[0] + "." + $drv.Trim().Split(".")[1]) -lt $need) {
            Warn "Your NVIDIA driver is too old for GPU acceleration (need $need or newer)."
            Warn "Opening the NVIDIA driver download page - install it after this setup finishes."
            Start-Process "https://www.nvidia.com/en-us/drivers/"
        }
    } else { Warn "Could not read the NVIDIA driver version (nvidia-smi not found)." }
}

# ---------------------------------------------------------------- 2. Visual C++ runtime
Step "Checking Microsoft Visual C++ Runtime (needed by PyTorch)"
$vc = Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\X64" -ErrorAction SilentlyContinue
if (-not $vc) { $vc = Get-ItemProperty "HKLM:\SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\X64" -ErrorAction SilentlyContinue }
if ($vc -and $vc.Installed -eq 1 -and [int]$vc.Minor -ge 40) {
    Good "Already installed ($($vc.Version))"
} else {
    $vcExe = Join-Path $SetupDir "vc_redist.x64.exe"
    if (Download $VcUrl $vcExe) {
        Info "Installing Visual C++ Runtime..."
        if (Test-Admin) {
            $p = Start-Process -FilePath $vcExe -ArgumentList "/install /quiet /norestart" -Wait -PassThru
        } else {
            Info "Windows will ask for permission (admin needed for this component)."
            $p = Start-Process -FilePath $vcExe -ArgumentList "/install /passive /norestart" -Verb RunAs -Wait -PassThru
        }
        $c = $p.ExitCode
        Log "vc_redist exit code $c"
        if ($c -in 0, 1638, 3010, $null) { Good "Visual C++ Runtime installed" }
        else { Warn "Visual C++ Runtime install returned $c - PyTorch may not start. Install it from $VcUrl" }
        Remove-Item -LiteralPath $vcExe -Force -ErrorAction SilentlyContinue
    } else { Warn "Could not download the Visual C++ Runtime. Install it later from $VcUrl" }
}

# ---------------------------------------------------------------- 3. python
Step "Setting up Python"
$py = Join-Path $PyDir "python.exe"
if (Test-Python $py) {
    Good "Python already installed"
} else {
    $py = $null

    # --- method A: portable Python (recommended, cannot conflict with anything)
    Info "Installing portable Python 3.12 into $PyDir ..."
    $url = $PbsPinned
    try {
        $rel = Invoke-RestMethod -Uri $PbsApi -UseBasicParsing -UserAgent $UA
        $asset = $rel.assets | Where-Object { $_.name -match '^cpython-3\.12\.\d+\+\d+-x86_64-pc-windows-msvc-install_only\.tar\.gz$' } | Select-Object -First 1
        if ($asset) { $url = $asset.browser_download_url }
    } catch { Info "Using the built-in download link." }
    $tgz = Join-Path $SetupDir "python-portable.tar.gz"
    if (Download $url $tgz) {
        $tmp = Join-Path $SetupDir "py_tmp"
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $tmp | Out-Null
        $code = Run "$env:SystemRoot\System32\tar.exe" "-xzf `"$tgz`" -C `"$tmp`""
        $inner = Join-Path $tmp "python"
        if ($code -eq 0 -and (Test-Path -LiteralPath (Join-Path $inner "python.exe"))) {
            Get-ChildItem -LiteralPath $PyDir -Force -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
            Get-ChildItem -LiteralPath $inner -Force | Move-Item -Destination $PyDir -Force
            if (Test-Python (Join-Path $PyDir "python.exe")) { $py = Join-Path $PyDir "python.exe"; Good "Portable Python installed" }
        } else { Warn "Could not unpack portable Python (code $code)." }
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $tgz -Force -ErrorAction SilentlyContinue
    } else { Warn "Portable Python download failed." }

    # --- method B: official python.org installer into the app folder
    if (-not $py) {
        Info "Trying the official Python $PyVersion installer..."
        $inst = Join-Path $SetupDir "python-installer.exe"
        if (Download $PyUrl $inst) {
            $plog = Join-Path $LogDir "python-installer.log"
            $code = Run $inst "/quiet /log `"$plog`" InstallAllUsers=0 TargetDir=`"$PyDir`" Include_launcher=0 Include_test=0 Include_doc=0 Include_tcltk=1 Include_pip=1 PrependPath=0 Shortcuts=0 AssociateFiles=0 CompileAll=0"
            if (Test-Python (Join-Path $PyDir "python.exe")) { $py = Join-Path $PyDir "python.exe"; Good "Python installed" }
            else { Warn "Official installer did not finish (code $code)." }
        }
    }

    # --- method C: a compatible Python that is already on this PC
    if (-not $py) {
        Info "Looking for an existing Python 3.10-3.12 on this PC..."
        $cands = @()
        foreach ($v in @("3.12", "3.11", "3.10")) {
            try { $p = (& py.exe "-$v" -c "import sys;print(sys.executable)" 2>$null); if ($p) { $cands += $p.Trim() } } catch {}
        }
        $cands += Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python31[012]\python.exe", "$env:ProgramFiles\Python31[012]\python.exe" -ErrorAction SilentlyContinue | ForEach-Object FullName
        foreach ($c in $cands) { if (Test-Python $c) { $py = $c; Good "Using existing Python: $c"; break } }
    }

    # --- method D: winget
    if (-not $py -and (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
        Info "Installing Python 3.12 with winget..."
        Run "winget.exe" "install --id Python.Python.3.12 -e --scope user --silent --accept-package-agreements --accept-source-agreements" | Out-Null
        $c = Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c -and (Test-Python $c.FullName)) { $py = $c.FullName; Good "Python installed with winget" }
    }
}
if (-not $py) { Fail "Python could not be installed. Check your internet connection or antivirus, then run Repair." }
Good "Python: $py"

# ---------------------------------------------------------------- python environment
$vpy = Join-Path $VenvDir "Scripts\python.exe"
# a venv that was moved / copied, lost its pyvenv.cfg or points to a Python that is gone is rebuilt
function Test-Venv {
    $cfg = Join-Path $VenvDir "pyvenv.cfg"
    if (-not (Test-Path -LiteralPath $vpy) -or -not (Test-Path -LiteralPath $cfg)) { return $false }
    $home_ = (Get-Content -LiteralPath $cfg | Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1)
    if ($home_) {
        $h = ($home_ -replace '^\s*home\s*=\s*', '').Trim()
        if (-not (Test-Path -LiteralPath (Join-Path $h "python.exe"))) { return $false }
    }
    return ((Run $vpy "-c `"import sys`"") -eq 0)
}
if ((Test-Path -LiteralPath $vpy) -and -not (Test-Venv)) {      # (an empty venv folder is simply a new install)
    Warn "The program's Python environment is broken or was moved - rebuilding it (the libraries are installed again)"
    Remove-Item -LiteralPath $VenvDir -Recurse -Force -ErrorAction SilentlyContinue
}
if (-not (Test-Path -LiteralPath $vpy)) {
    Info "Creating the program's Python environment..."
    Get-ChildItem -LiteralPath $VenvDir -Force -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    $code = Run $py "-m venv `"$VenvDir`""
    if ($code -ne 0 -or -not (Test-Path -LiteralPath $vpy)) {
        Warn "Standard environment failed (code $code), retrying with copied files..."
        $code = Run $py "-m venv --copies `"$VenvDir`""
    }
    if (-not (Test-Path -LiteralPath $vpy)) { Fail "Could not create the Python environment." }
}
Info "Updating pip..."
Run $vpy "-m pip install --upgrade pip wheel setuptools --disable-pip-version-check --no-warn-script-location" | Out-Null
if ((Run $vpy "-m pip --version") -ne 0) {
    Run $vpy "-m ensurepip --upgrade" | Out-Null
    if ((Run $vpy "-m pip --version") -ne 0) { Fail "pip is not working in the Python environment." }
}
Good "Python environment ready"

# ---------------------------------------------------------------- 4. pytorch
Step "Installing PyTorch for your $vendor graphics card"
Info "Large download (about 2-3 GB) - this can take 5-20 minutes. Please wait..."
switch ($vendor) {
    "nvidia" { $code = Run $vpy "-m pip install torch torchvision --index-url https://download.pytorch.org/whl/$cudaTag --disable-pip-version-check" }
    "amd"    { $code = Run $vpy "-m pip install --pre torch-directml --disable-pip-version-check" }
    "intel"  { $code = Run $vpy "-m pip install --pre torch-directml --disable-pip-version-check" }
    default  { $code = Run $vpy "-m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --disable-pip-version-check" }
}
if ($code -ne 0) { Fail "PyTorch installation failed." }
$chk = Join-Path $SetupDir "torch-check.txt"
Invoke-Cmd "`"$vpy`" -c `"import torch;print('cuda' if torch.cuda.is_available() else 'ok')`" > `"$chk`" 2>nul" | Out-Null
$check = (Get-Content -LiteralPath $chk -ErrorAction SilentlyContinue | Select-Object -Last 1)
if ($check) { $check = "$check".Trim() }
if ($check -ne "cuda" -and $check -ne "ok") { Fail "PyTorch was installed but does not start. See the log." }
Good "PyTorch ready ($check)"
if ($vendor -eq "nvidia" -and $check -ne "cuda") {
    Write-Host "      NOTE: CUDA not available - update your NVIDIA driver for GPU speed." -ForegroundColor Yellow
}

# ---------------------------------------------------------------- 4b. ONNX Runtime (AI colorizer)
Info "Installing ONNX Runtime for the colorizer..."
switch ($vendor) {
    "nvidia" { $ortPkg = "onnxruntime-gpu" }
    "amd"    { $ortPkg = "onnxruntime-directml" }
    "intel"  { $ortPkg = "onnxruntime-directml" }
    default  { $ortPkg = "onnxruntime" }
}
# onnxruntime-gpu 1.27+ is built for CUDA 13, 1.22-1.26 for CUDA 12 (1.21 on Windows: CUDA 11 by mistake).
# Match it to the CUDA version of the PyTorch that was just installed.
$ortSpec = "$ortPkg>=1.21"
if ($vendor -eq "nvidia") {
    $tcuda = (& $vpy -c "import torch;print((torch.version.cuda or '12').split('.')[0])" 2>$null)
    if ("$tcuda".Trim() -eq "13") { $ortSpec = "onnxruntime-gpu>=1.27" } else { $ortSpec = "onnxruntime-gpu>=1.22,<1.27" }
    Info "PyTorch uses CUDA $("$tcuda".Trim()) -> $ortSpec"
}
Run $vpy "-m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml" | Out-Null
if ((Run $vpy "-m pip install `"$ortSpec`" --disable-pip-version-check") -ne 0) {
    Warn "$ortPkg failed - installing the CPU version so colorizing still works (slower)."
    Run $vpy "-m pip install onnxruntime --disable-pip-version-check" | Out-Null
}
Good "ONNX Runtime ready ($ortPkg)"

# ---------------------------------------------------------------- 5. python libraries
Step "Installing All In One Cinema 3D Deluxe libraries"
Info "Installing transformers, customtkinter and other libraries..."
$req = Join-Path $AppDir "requirements.txt"
if ((Run $vpy "-m pip install -r `"$req`" --disable-pip-version-check") -ne 0) { Fail "Library installation failed." }
Good "Libraries installed"
# TensorRT is not used (plain CUDA at its fastest settings). Engines built by an earlier version are removed
# to free disk space.
$trtCache = Join-Path $AppDir "models\trt_cache"
if (Test-Path -LiteralPath $trtCache) {
    Remove-Item -LiteralPath $trtCache -Recurse -Force -ErrorAction SilentlyContinue
    Info "Removed the old TensorRT engines (not used any more)"
}

# Qwen-Image-Edit was removed from the program: delete its model folder from older installs (about 17 GB).
$qwenDir = Join-Path $AppDir "models\qwen_image_edit"
if (Test-Path -LiteralPath $qwenDir) {
    Remove-Item -LiteralPath $qwenDir -Recurse -Force -ErrorAction SilentlyContinue
    Info "Removed the old Qwen-Image-Edit model (not used any more, about 17 GB freed)"
}

# ColorMNet was removed from the program: delete its old folder (code, weights, backbones).
$cmnetDir = Join-Path $AppDir "models\colorize\colormnet"
if (Test-Path -LiteralPath $cmnetDir) {
    Remove-Item -LiteralPath $cmnetDir -Recurse -Force -ErrorAction SilentlyContinue
    Info "Removed the old ColorMNet model (not used any more)"
}

# Make AI photos (RealVisXL): diffusers + accelerate, NVIDIA only. accelerate lists torch as a requirement ->
# --no-deps, so pip can never swap PyTorch.
if ($vendor -eq "nvidia") {
    Info "Installing the libraries for the AI photo maker..."
    # a diffusers from an earlier install may need huggingface_hub 1.x+ (breaks transformers 4.x): replace it
    $q0 = Run $vpy "-m pip uninstall -y diffusers"
    $q1 = Run $vpy "-m pip install `"diffusers>=0.35`" psutil `"huggingface_hub>=0.34,<1.0`" --disable-pip-version-check"
    $q2 = Run $vpy "-m pip install `"accelerate>=1.0`" --no-deps --disable-pip-version-check"
    if (($q1 -ne 0) -or ($q2 -ne 0)) { Warn "AI photo maker libraries not installed - they install on first use." }
    else { Good "AI photo maker libraries installed" }
}

# optional: iPhone photos (HEIC) for 📥 Import photos - never fatal
$qh = Run $vpy "-m pip install `"pillow-heif>=0.18`" --no-deps --disable-pip-version-check"
if ($qh -eq 0) { Good "iPhone (HEIC) photo support installed" } else { Info "HEIC photo support not installed (optional)" }

# optional: Demucs AI voice separation for the Audio tab (5.1 upmix). Installed WITHOUT touching PyTorch:
# every package that lists torch/torchaudio as a requirement is installed with --no-deps (otherwise pip would
# swap in a different PyTorch). torchaudio is optional: since 2.9 it needs TorchCodec + FFmpeg DLLs to read
# files, so the program's own runner (auto3d\demucs_run.py) reads and writes the WAV files itself.
Info "Installing Demucs (AI voice separation for surround upmix)..."
$tv = (& $vpy -c "import torch;print(torch.__version__.split('+')[0])" 2>$null)
if ($tv) {
    $taIndex = if ($vendor -eq "nvidia") { "https://download.pytorch.org/whl/$cudaTag" } else { "https://download.pytorch.org/whl/cpu" }
    $c0 = Run $vpy "-m pip install `"torchaudio==$tv`" --no-deps --index-url $taIndex --disable-pip-version-check"
    if ($c0 -ne 0) { Info "torchaudio $tv not available for this PyTorch - not needed, the program reads the audio itself" }
    $c1 = Run $vpy "-m pip install omegaconf retrying submitit treetable einops julius pyyaml tqdm numpy --disable-pip-version-check"
    $c2 = Run $vpy "-m pip install demucs==4.0.1 dora-search openunmix --no-deps --disable-pip-version-check"
    $c3 = Run $vpy "-m pip install lameenc --disable-pip-version-check"           # MP3 output only - optional
    $chkOut = Join-Path $SetupDir "demucs-check.txt"
    $c4 = Invoke-Cmd "cd /d `"$AppDir`" && `"$vpy`" -m auto3d.demucs_run --check > `"$chkOut`" 2>&1"
    $msg = (Get-Content -LiteralPath $chkOut -Encoding UTF8 -ErrorAction SilentlyContinue | Select-Object -Last 3) -join " "
    Log "  demucs check: exit $c4 $msg"
    if (($c1 -ne 0) -or ($c2 -ne 0) -or ($c4 -ne 0)) {
        Warn "Demucs could not be installed - the Audio tab will use the classic upmixer instead."
        if ($msg) { Warn "  reason: $msg" }
    } else { Good "Demucs installed ($msg)" }
}

# ---------------------------------------------------------------- 6. ffmpeg
Step "Installing ffmpeg (video engine with NVIDIA/AMD/Intel hardware encoding)"
if (-not (Test-Path (Join-Path $FfDir "bin\ffmpeg.exe"))) {
    $zip = Join-Path $SetupDir "ffmpeg.zip"
    $tmp = Join-Path $SetupDir "ffmpeg_tmp"
    $installed = $false
    foreach ($u in $FfmpegUrls) {
        if (-not (Download $u $zip)) { Warn "Mirror failed: $u"; continue }
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $tmp | Out-Null
        if ((Run "$env:SystemRoot\System32\tar.exe" "-xf `"$zip`" -C `"$tmp`"") -ne 0) {
            try { Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force } catch { Warn "Archive damaged, trying next mirror"; continue }
        }
        $exe = Get-ChildItem -LiteralPath $tmp -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $exe) { Warn "Archive has no ffmpeg.exe, trying next mirror"; continue }
        $binDir = Split-Path -Parent $exe.FullName
        if (Test-Path -LiteralPath $FfDir) { Remove-Item -LiteralPath $FfDir -Recurse -Force }
        New-Item -ItemType Directory -Force -Path (Join-Path $FfDir "bin") | Out-Null
        Get-ChildItem -LiteralPath $binDir -File | Copy-Item -Destination (Join-Path $FfDir "bin") -Force
        if ((Run (Join-Path $FfDir "bin\ffmpeg.exe") "-hide_banner -version") -eq 0) { $installed = $true; break }
        Warn "Downloaded ffmpeg does not start, trying next mirror"
    }
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
    if (-not $installed) {
        # last resort: winget
        if (Get-Command winget.exe -ErrorAction SilentlyContinue) {
            Info "Trying winget..."
            Run "winget.exe" "install --id Gyan.FFmpeg -e --silent --accept-package-agreements --accept-source-agreements" | Out-Null
            $w = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($w) {
                New-Item -ItemType Directory -Force -Path (Join-Path $FfDir "bin") | Out-Null
                Get-ChildItem -LiteralPath (Split-Path -Parent $w.FullName) -File | Copy-Item -Destination (Join-Path $FfDir "bin") -Force
            }
        }
    }
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item $zip -Force -ErrorAction SilentlyContinue
}
if (-not (Test-Path (Join-Path $FfDir "bin\ffmpeg.exe"))) {
    Fail ("ffmpeg could not be downloaded from any mirror. If you use a VPN, firewall or antivirus web filter, " +
          "allow github.com and gyan.dev, then run Repair. Or download ffmpeg yourself and copy ffmpeg.exe and " +
          "ffprobe.exe into: " + (Join-Path $FfDir "bin"))
}
Good "ffmpeg ready"

# ---------------------------------------------------------------- 7. depth models
Step "Downloading ALL AI models now (colorize, restore/upscale, faces, 3D depth, audio, subtitles and the example photos - about 15 GB, this takes a while)"
$env:HF_HOME = Join-Path $AppDir "models"
$scriptDir = $PSScriptRoot
if (-not $SkipModel) {
    $code = Run-PyLive $vpy (Join-Path $scriptDir "download_models.py") ""
    if ($code -eq 3) {
        # the Colorize tab's models MUST be installed (the program never downloads them while colorizing)
        Warn "Some colour models are missing - trying the Colorize models once more..."
        $code = Run-PyLive $vpy (Join-Path $scriptDir "download_models.py") "--colour-only"
        if ($code -eq 3) {
            Warn "COLOUR MODELS ARE STILL MISSING. Check the internet connection (VPN / firewall / antivirus web filter),"
            Warn "then run download_models.bat in the program folder. The Colorize tab asks before using a missing model."
        } else { Good "All colour models installed" }
    }
    elseif ($code -ne 0) { Warn "Some models are not downloaded yet - run download_models.bat later (or they download on first use)." }
    else { Good "Models ready - nothing has to download when you use the program" }
}

# ---------------------------------------------------------------- 8. self-test
# last guard: whatever was installed above, huggingface_hub must fit transformers 4.x
$hubFix = Run $vpy "-m pip install `"huggingface_hub>=0.34,<1.0`" --disable-pip-version-check"
Step "Testing the installation"
$code = Run-PyScript $vpy (Join-Path $scriptDir "verify.py")
if ($code -ne 0) { Fail "The self-test found a problem (see the red lines above)." }
Good "All components work"

# ---------------------------------------------------------------- shortcuts
if ($Shortcut) {
    # the icons start the self-checking launcher (it repairs a moved / broken Python before starting)
    $target = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
    $launch = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $AppDir 'start.ps1')`""
    $icon = Join-Path $AppDir "assets\icon.ico"
    $desk = [Environment]::GetFolderPath("Desktop")
    New-Shortcut (Join-Path $desk "All In One Cinema 3D Deluxe.lnk") $target $launch $AppDir $icon
    $menu = Join-Path ([Environment]::GetFolderPath("Programs")) "All In One Cinema 3D Deluxe"
    New-Item -ItemType Directory -Force -Path $menu | Out-Null
    New-Shortcut (Join-Path $menu "All In One Cinema 3D Deluxe.lnk") $target $launch $AppDir $icon
    New-Shortcut (Join-Path $menu "Uninstall All In One Cinema 3D Deluxe.lnk") (Join-Path $AppDir "uninstall.bat") "" $AppDir $icon
    Good "Desktop and Start Menu icons created"
    try { & "$env:SystemRoot\System32\ie4uinit.exe" -show } catch {}   # refresh icon cache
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

[guid]::NewGuid().ToString() | Set-Content -LiteralPath (Join-Path $AppDir ".aivc-install-id") -Encoding ASCII
Write-Host ""
Write-Host "==============================================" -ForegroundColor Green
Write-Host "   All In One Cinema 3D Deluxe is installed and ready!" -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green
Log "SUCCESS"
Start-Sleep 2
exit 0
