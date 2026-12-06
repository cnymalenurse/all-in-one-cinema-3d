@echo off
rem Builds Output\AllInOneCinema3DDeluxe_Setup_Internet_Required.exe (one-click installer) with Inno Setup 6
title Build All In One Cinema 3D Deluxe installer
cd /d "%~dp0"
set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" (
  echo Inno Setup not found - installing it with winget...
  winget install --id JRSoftware.InnoSetup -e --accept-source-agreements --accept-package-agreements
  set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
  if not exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
)
"%ISCC%" "installer\AllInOneCinema3DDeluxe.iss"
if errorlevel 1 (echo Build failed. & pause & exit /b 1)

rem ---- optional code signing (removes the Windows "unknown publisher" warning) ----
rem Put your code-signing certificate next to this file as  signing\certificate.pfx  and its password in
rem signing\password.txt  (or set SIGN_PFX / SIGN_PASS). Needs signtool.exe (Windows SDK).
if not defined SIGN_PFX if exist "signing\certificate.pfx" set "SIGN_PFX=%~dp0signing\certificate.pfx"
if not defined SIGN_PASS if exist "signing\password.txt" set /p SIGN_PASS=<"signing\password.txt"
if not defined SIGN_PFX goto :nosign
set "SIGNTOOL="
for /f "delims=" %%S in ('dir /b /s "%ProgramFiles(x86)%\Windows Kits\10\bin\*signtool.exe" 2^>nul ^| findstr /i "x64"') do set "SIGNTOOL=%%S"
if not defined SIGNTOOL echo signtool.exe not found - install the Windows SDK to sign. The installer is unsigned.& goto :nosign
"%SIGNTOOL%" sign /f "%SIGN_PFX%" /p "%SIGN_PASS%" /fd sha256 /tr http://timestamp.digicert.com /td sha256 "Output\AllInOneCinema3DDeluxe_Setup_Internet_Required.exe"
if errorlevel 1 (echo Signing failed - the installer is unsigned.) else (echo Installer signed.)
:nosign
echo.
echo Done! Your installer is: %~dp0Output\AllInOneCinema3DDeluxe_Setup_Internet_Required.exe
explorer "%~dp0Output"
pause
