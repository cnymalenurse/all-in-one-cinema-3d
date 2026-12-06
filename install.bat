@echo off
rem All In One Cinema 3D Deluxe - quick install without the Setup.exe
rem (if started inside the zip / a temporary folder, the installer copies the program to your user folder first)
title All In One Cinema 3D Deluxe installer
cd /d "%~dp0"
if not exist "%~dp0installer\setup.ps1" (
  echo.
  echo  Windows opened only this one file from the zip.
  echo  Please right-click the zip file, choose "Extract All", open the extracted folder
  echo  and double-click install.bat there.
  echo.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\setup.ps1" -AppDir "%~dp0." -Shortcut
if errorlevel 1 exit /b 1
echo.
echo All In One Cinema 3D Deluxe is installed - start it from the desktop icon.
pause
