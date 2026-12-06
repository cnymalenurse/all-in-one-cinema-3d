@echo off
rem All In One Cinema 3D Deluxe - download (or finish downloading) ALL AI models, so nothing downloads on first use.
rem Safe to run again: finished files are skipped, interrupted ones continue where they stopped.
title All In One Cinema 3D Deluxe - downloading AI models
cd /d "%~dp0"
chcp 65001 >nul
set "HF_HOME=%~dp0models"
set PYTHONUTF8=1
if not exist "venv\Scripts\python.exe" (
  echo All In One Cinema 3D Deluxe is not installed yet - run install.bat first.
  pause
  exit /b 1
)
set "DL=%~dp0setup\download_models.py"
if not exist "%DL%" set "DL=%~dp0installer\download_models.py"
"venv\Scripts\python.exe" -u "%DL%" %*
echo.
pause
