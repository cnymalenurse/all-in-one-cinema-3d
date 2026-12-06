@echo off
rem Starts All In One Cinema 3D Deluxe through the self-checking launcher (repairs a moved / broken Python first)
cd /d "%~dp0"
if not exist "%~dp0start.ps1" (
  echo Please right-click the zip file and choose "Extract All", then start the program from the extracted folder.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0start.ps1" %*
