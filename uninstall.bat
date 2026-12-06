@echo off
rem All In One Cinema 3D Deluxe - uninstaller for installs made with install.bat
rem (If you used AllInOneCinema3DDeluxe_Setup_Internet_Required.exe, uninstall from Settings > Apps instead.)
title Uninstall All In One Cinema 3D Deluxe
cd /d "%~dp0"
echo This removes All In One Cinema 3D Deluxe's Python, PyTorch, ffmpeg, AI models and shortcuts
echo from: %~dp0
echo Your converted 3D movies are NOT deleted.
echo What the program learned (and your colour pins, profiles, settings, the fine-tuned colour model and error
echo reports) is kept in Documents\All In One Cinema 3D Deluxe - Restore - a reinstall puts it back by itself.
echo.
choice /m "Uninstall All In One Cinema 3D Deluxe now"
if errorlevel 2 exit /b 0
echo Saving what the program learned (one last backup)...
if exist "venv\Scripts\python.exe" "venv\Scripts\python.exe" -m auto3d.learn_backup --backup --uninstall
if exist "setup\python-installer.exe" if exist "python\python.exe" "setup\python-installer.exe" /uninstall /quiet
for %%D in (venv ffmpeg models python setup temp logs auto3d\__pycache__) do if exist "%%D" rmdir /s /q "%%D"
del /q install-log.txt 2>nul
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "[Environment]::GetFolderPath('Desktop')"`) do del /q "%%P\All In One Cinema 3D Deluxe.lnk" 2>nul
if exist "%APPDATA%\Microsoft\Windows\Start Menu\Programs\All In One Cinema 3D Deluxe" rmdir /s /q "%APPDATA%\Microsoft\Windows\Start Menu\Programs\All In One Cinema 3D Deluxe"
choice /m "Also remove saved settings"
if errorlevel 2 goto done
if exist "settings" rmdir /s /q "settings"
:done
echo.
echo All In One Cinema 3D Deluxe components removed. Your movies in "3D Movies" were kept.
echo.
echo What the program learned is KEPT in Documents\All In One Cinema 3D Deluxe - Restore
echo (installing again puts it back by itself - delete that folder yourself if you want no traces left).
powershell -NoProfile -Command "Add-Type -AssemblyName PresentationFramework; $d=[Environment]::GetFolderPath('MyDocuments'); [System.Windows.MessageBox]::Show(('All In One Cinema 3D Deluxe has been removed.' + [char]10 + [char]10 + 'What the program learned (and your recipes, colour pins, profiles, settings and error reports) is KEPT here:' + [char]10 + [char]10 + $d + '\All In One Cinema 3D Deluxe - Restore' + [char]10 + [char]10 + 'Installing the program again puts it all back by itself. If you want no traces left, delete that folder yourself.'), 'All In One Cinema 3D Deluxe') | Out-Null" 2>nul
pause
