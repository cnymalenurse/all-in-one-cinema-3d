# All In One Cinema 3D Deluxe - self-checking start (the desktop / Start Menu icons run this, hidden).
# Before starting it checks that the program's private Python and its environment are really there and usable.
# If not (moved folder, deleted temp copy, half-finished install), it explains it in plain words and repairs it
# with one click, instead of Windows' "No Python at ..." / "No pyvenv.cfg file" messages.
param([Parameter(ValueFromRemainingArguments = $true)] $Rest)

$App   = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv  = Join-Path $App "venv"
$PyW   = Join-Path $Venv "Scripts\pythonw.exe"
$Cfg   = Join-Path $Venv "pyvenv.cfg"
$Setup = Join-Path $App "installer\setup.ps1"
if (-not (Test-Path -LiteralPath $Setup)) { $Setup = Join-Path $App "setup\setup.ps1" }
Add-Type -AssemblyName System.Windows.Forms
$Title = "All In One Cinema 3D Deluxe"

function Ask($text) {
    return [System.Windows.Forms.MessageBox]::Show($text, $Title, "YesNo", "Warning") -eq "Yes"
}

function Test-TempPlace($p) {
    try {
        $full = [IO.Path]::GetFullPath($p).TrimEnd('\') + '\'
        $tmp  = [IO.Path]::GetFullPath($env:TEMP).TrimEnd('\') + '\'
        if ($full.StartsWith($tmp, [StringComparison]::OrdinalIgnoreCase)) { return $true }
        if ($full -match '\.zip(\.[0-9a-zA-Z]+)?\\') { return $true }
    } catch {}
    return $false
}

function Problem {
    # -> "" when everything is fine, otherwise a plain-English description
    if (-not (Test-Path -LiteralPath $PyW)) { return "The program's Python is not installed (yet)." }
    if (-not (Test-Path -LiteralPath $Cfg)) { return "The program's Python environment is incomplete (no pyvenv.cfg)." }
    $line = Get-Content -LiteralPath $Cfg | Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1
    if ($line) {
        $h = ($line -replace '^\s*home\s*=\s*', '').Trim()
        if (-not (Test-Path -LiteralPath (Join-Path $h "python.exe"))) {
            return "The program's Python environment points to a Python that is gone:`n$h`n(the folder was moved, or it was installed in a temporary folder)."
        }
    }
    return ""
}

if (Test-TempPlace $App) {
    if (Ask ("This copy of All In One Cinema 3D Deluxe is in a temporary folder (opened inside the zip):`n$App`n`n" +
             "Windows deletes that folder, so the program can't run from there.`n`n" +
             "Copy it to your user folder and install it there now?`n(New desktop icons are made; this takes a while.)")) {
        Start-Process powershell -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$Setup`"",
                                                 "-AppDir", "`"$App`"", "-Shortcut")
    }
    exit 1
}

$p = Problem
if ($p) {
    if (-not (Ask ("$p`n`nRepair it now? The missing parts are downloaded and installed again (needs the internet; " +
                   "can take a while). Your settings, profiles and movies are kept."))) { exit 1 }
    $proc = Start-Process powershell -PassThru -Wait -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", "`"$Setup`"", "-AppDir", "`"$App`"", "-Shortcut", "-SkipModel")
    $p = Problem
    if ($p) {
        [System.Windows.Forms.MessageBox]::Show("The repair did not finish:`n$p`n`nSee logs\install-log.txt, or run install.bat again.",
                                                $Title, "OK", "Error") | Out-Null
        exit 1
    }
}

$argList = @("-m", "auto3d") + @($Rest | Where-Object { $_ })
Start-Process -FilePath $PyW -ArgumentList $argList -WorkingDirectory $App
