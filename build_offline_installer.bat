@echo off
rem =====================================================================================================
rem  All In One Cinema 3D Deluxe - builds the OFFLINE one-click installer (no internet needed to install)
rem
rem  Run this ONCE on a Windows PC that IS online (best: an NVIDIA PC like the ones you install on).
rem   1. installs everything into THIS folder (Python, PyTorch, ffmpeg) - skipped parts that are already done
rem   2. downloads EVERY AI model (all depth models, colour models, RealVisXL, all Whisper
rem      sizes, Demucs, ...) - about 30-40 GB, it continues where it stopped if the connection drops
rem   3. checks that everything is here, then packs it all with Inno Setup into
rem        Output\Internet Free\AllInOneCinema3DDeluxe_Setup_Internet_Free.exe  (+ AllInOneCinema3DDeluxe_Setup_Internet_Free-*.bin pieces)
rem  Copy the WHOLE Output\Internet Free folder to the other PC (USB drive) and double-click the .exe there.
rem  Needs about 90 GB free on this drive (the files + the installer pieces). Takes a few hours.
rem =====================================================================================================
title Build the OFFLINE All In One Cinema 3D Deluxe installer
cd /d "%~dp0"
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist "installer\offline" mkdir "installer\offline"

echo.
echo === Step 1 of 4: install the program into this folder (Python, PyTorch, ffmpeg) ===
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\setup.ps1" -AppDir "%~dp0." -SkipModel
if errorlevel 1 (echo. & echo The install step failed - see logs\install-log.txt, fix it and run this again. & pause & exit /b 1)
set "VPY=%~dp0venv\Scripts\python.exe"

echo.
echo === Step 2 of 4: download EVERY AI model (30-40 GB - this takes a while) ===
set "HF_HOME=%~dp0models"
"%VPY%" "%~dp0installer\download_models.py" --all-whisper --report "%~dp0installer\offline\models.json"

echo.
echo === Step 3 of 4: Visual C++ runtime for the installer, and the final check ===
if not exist "installer\offline\vc_redist.x64.exe" (
  powershell -NoProfile -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile '%~dp0installer\offline\vc_redist.x64.exe'"
)
"%VPY%" "%~dp0installer\make_offline.py" --report "%~dp0installer\offline\models.json"
set "CHK=%errorlevel%"
if "%CHK%"=="1" (echo. & echo Fix the problem listed above, then run this again. & pause & exit /b 1)
if "%CHK%"=="2" (
  echo.
  echo Some models are missing ^(listed above^). Usually running this again downloads them.
  choice /C YN /M "Build the offline installer WITHOUT them anyway"
  if errorlevel 2 (echo Run build_offline_installer.bat again to finish the downloads. & pause & exit /b 1)
  "%VPY%" "%~dp0installer\make_offline.py" --allow-missing >nul
)

echo.
echo === Step 4 of 4: pack everything into the offline setup.exe (Inno Setup) ===
set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" (
  echo Inno Setup not found - installing it with winget...
  winget install --id JRSoftware.InnoSetup -e --accept-source-agreements --accept-package-agreements
  set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
  if not exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
)
if exist "Output\Internet Free" rmdir /s /q "Output\Internet Free"
"%ISCC%" "installer\AllInOneCinema3DDeluxe_Offline.iss"
if errorlevel 1 (echo. & echo Packing failed - see the lines above. & pause & exit /b 1)

rem optional code signing, same as build_installer.bat (signing\certificate.pfx + signing\password.txt)
if not defined SIGN_PFX if exist "signing\certificate.pfx" set "SIGN_PFX=%~dp0signing\certificate.pfx"
if not defined SIGN_PASS if exist "signing\password.txt" set /p SIGN_PASS=<"signing\password.txt"
if defined SIGN_PFX (
  for /f "delims=" %%S in ('dir /b /s "%ProgramFiles(x86)%\Windows Kits\10\bin\*signtool.exe" 2^>nul ^| findstr /i "x64"') do set "SIGNTOOL=%%S"
)
if defined SIGNTOOL "%SIGNTOOL%" sign /f "%SIGN_PFX%" /p "%SIGN_PASS%" /fd sha256 /tr http://timestamp.digicert.com /td sha256 "Output\Internet Free\AllInOneCinema3DDeluxe_Setup_Internet_Free.exe"

echo.
echo Optional: also pack the finished installer into ONE zip file named
echo   "AllInOneCinema3DDeluxe - Internet Free.zip"  (handy for copying; needs about as much space again)
choice /C YN /M "Make the Internet Free zip too"
if errorlevel 2 goto :nozip
if exist "Output\AllInOneCinema3DDeluxe - Internet Free.zip" del "Output\AllInOneCinema3DDeluxe - Internet Free.zip"
"%SystemRoot%\System32\tar.exe" -a -c -f "Output\AllInOneCinema3DDeluxe - Internet Free.zip" -C "Output" "Internet Free"
if errorlevel 1 (echo Could not make the zip - copy the "Internet Free" folder instead.) else (echo Made: Output\AllInOneCinema3DDeluxe - Internet Free.zip)
:nozip

echo.
echo =====================================================================================================
echo  Done! The offline installer is in:  %~dp0Output\Internet Free
echo  Copy the WHOLE folder (the .exe AND all the .bin files) to the other PC and run
echo  AllInOneCinema3DDeluxe_Setup_Internet_Free.exe - it asks where to install and needs no internet.
echo =====================================================================================================
explorer "%~dp0Output\Internet Free"
pause
