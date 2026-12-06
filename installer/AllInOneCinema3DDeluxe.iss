; All In One Cinema 3D Deluxe - one-click Windows installer (Inno Setup 6)
; Build: run build_installer.bat (or: ISCC.exe installer\AllInOneCinema3DDeluxe.iss)
; Output: Output\AllInOneCinema3DDeluxe_Setup_Internet_Required.exe

#define AppName "All In One Cinema 3D Deluxe"
#define AppVersion "1.4.0"
#define AppPublisher "Michael Curkendall"

[Setup]
ChangesAssociations=yes
AppId={{4BACAE60-AFAE-5B67-BE0B-23DCC722BCFF}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName=C:\{#AppName}
DisableDirPage=no
DirExistsWarning=no
DefaultGroupName={#AppName}
UsePreviousGroup=no
AllowNoIcons=yes
PrivilegesRequired=admin
OutputDir=..\Output
OutputBaseFilename=AllInOneCinema3DDeluxe_Setup_Internet_Required
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\assets\icon.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
SetupWindowTitle=Setup - %1 (Internet Required)
WelcomeLabel2=This will install [name/ver] on your computer.%n%nINTERNET REQUIRED INSTALLER - an internet connection is needed during the install.%n%nAll In One Cinema 3D Deluxe converts 2D movies into Full SBS 3D automatically.%n%nThe installer also downloads everything it needs (Python, PyTorch for your NVIDIA or AMD graphics card, ffmpeg and the depth AI model). This is about 15 GB including 10 depth AI models, so it can take a while on slower connections.
SelectDirDesc=Where should [name] be installed?
SelectDirLabel3=Setup will install [name] into the following folder. Click Browse to choose a different location. Make sure the drive has at least 25 GB free (components + 10 depth AI models).

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop icon"; GroupDescription: "Shortcuts:"; Flags: checkedonce

[InstallDelete]

[Dirs]
; full folder layout - normal users need write access because the app writes models, logs,
; settings, temporary 3D blocks and finished movies here
Name: "{app}"; Permissions: users-modify
Name: "{app}\auto3d"; Permissions: users-modify
Name: "{app}\assets"; Permissions: users-modify
Name: "{app}\setup"; Permissions: users-modify
Name: "{app}\python"; Permissions: users-modify
Name: "{app}\venv"; Permissions: users-modify
Name: "{app}\ffmpeg"; Permissions: users-modify
Name: "{app}\models"; Permissions: users-modify
Name: "{app}\temp"; Permissions: users-modify
Name: "{app}\logs"; Permissions: users-modify
Name: "{app}\settings"; Permissions: users-modify
Name: "{app}\3D Movies"; Permissions: users-modify; Flags: uninsneveruninstall

[Files]
Source: "..\auto3d\*"; DestDir: "{app}\auto3d"; Excludes: "__pycache__,*.pyc"; Flags: ignoreversion recursesubdirs
Source: "..\open_project.pyw"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\assets\*"; DestDir: "{app}\assets"; Flags: ignoreversion recursesubdirs
Source: "..\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion isreadme
Source: "..\HELP.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\video_colorizer\*"; DestDir: "{app}\video_colorizer"; Excludes: "__pycache__,*.pyc"; Flags: ignoreversion recursesubdirs
Source: "setup.ps1"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "download_models.py"; DestDir: "{app}\setup"; Flags: ignoreversion
; the 200 + 200 example photos for Claude Colorizer AI come with the installer (no searching / downloading);
; a user's own photos are kept (onlyifdoesntexist)
Source: "..\models\colorize\claude_examples\*"; DestDir: "{app}\models\colorize\claude_examples"; Excludes: "CLEANUP.csv"; Flags: ignoreversion recursesubdirs createallsubdirs onlyifdoesntexist
; list of shipped photos taken out of use (always the newest list)
Source: "..\models\colorize\claude_examples\CLEANUP.csv"; DestDir: "{app}\models\colorize\claude_examples"; Flags: ignoreversion
Source: "verify.py"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "..\All In One Cinema 3D Deluxe.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\start.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\download_models.bat"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\start.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\icon.ico"
Name: "{group}\Download all {#AppName} AI models"; Filename: "{app}\download_models.bat"; WorkingDir: "{app}"; IconFilename: "{app}\assets\icon.ico"
Name: "{group}\Repair {#AppName} components"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup\setup.ps1"" -AppDir ""{app}"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\icon.ico"
Name: "{group}\3D Movies folder"; Filename: "{app}\3D Movies"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\start.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\icon.ico"; Comment: "Convert 2D movies to 3D"; Tasks: desktopicon

[Registry]
; .ac3d project files open in the program (per user, removed on uninstall)
Root: HKA; Subkey: "Software\Classes\.ac3d"; ValueType: string; ValueName: ""; ValueData: "AllInOneCinema3DDeluxe.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\AllInOneCinema3DDeluxe.Project"; ValueType: string; ValueName: ""; ValueData: "All In One Cinema 3D Deluxe project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\AllInOneCinema3DDeluxe.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\assets\icon.ico"
Root: HKA; Subkey: "Software\Classes\AllInOneCinema3DDeluxe.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\venv\Scripts\pythonw.exe"" ""{app}\open_project.pyw"" ""%1"""

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup\setup.ps1"" -AppDir ""{app}"""; WorkingDir: "{app}"; StatusMsg: "Downloading and installing Python, PyTorch, ffmpeg and ALL AI models (about 15 GB - this can take 30-90 minutes)..."; Flags: waituntilterminated
; refresh the Windows icon cache so shortcuts show the new polarized-glasses icon
Filename: "{sys}\ie4uinit.exe"; Parameters: "-show"; Flags: runhidden skipifdoesntexist
; 💾 a new install / reinstall (any version): what was learned before is found and put back
Filename: "{app}\venv\Scripts\python.exe"; Parameters: "-m auto3d.learn_backup --restore"; WorkingDir: "{app}"; StatusMsg: "Restoring what the program learned before..."; Flags: runhidden skipifdoesntexist waituntilterminated
Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: "-m auto3d"; WorkingDir: "{app}"; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent skipifdoesntexist

[UninstallRun]
; 💾 one last learning backup into Documents\All In One Cinema 3D Deluxe - Restore (never deleted) - BEFORE anything is removed
Filename: "{app}\venv\Scripts\python.exe"; Parameters: "-m auto3d.learn_backup --backup --uninstall"; WorkingDir: "{app}"; Flags: runhidden skipifdoesntexist waituntilterminated; RunOnceId: "BackupLearning"
Filename: "{app}\setup\python-installer.exe"; Parameters: "/uninstall /quiet"; Flags: runhidden skipifdoesntexist waituntilterminated; RunOnceId: "RemovePrivatePython"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\ffmpeg"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\setup"
Type: filesandordirs; Name: "{app}\temp"
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}\auto3d\__pycache__"
Type: files; Name: "{app}\install-log.txt"
Type: dirifempty; Name: "{app}"

[Code]
function InitializeSetup(): Boolean;
begin
  Result := True;
  if not IsWin64 then
  begin
    MsgBox('All In One Cinema 3D Deluxe needs 64-bit Windows 10 or 11.', mbError, MB_OK);
    Result := False;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  SettingsDir: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    SettingsDir := ExpandConstant('{app}\settings');
    if DirExists(SettingsDir) then
      if UninstallSilent or (MsgBox('Also remove your saved All In One Cinema 3D Deluxe settings?', mbConfirmation, MB_YESNO) = IDYES) then
        DelTree(SettingsDir, True, True, True);
    RemoveDir(ExpandConstant('{app}\3D Movies'));   { only removed if empty }
    RemoveDir(ExpandConstant('{app}'));
    MsgBox('All In One Cinema 3D Deluxe has been removed. Your converted 3D movies were not touched'#13#10'(they stay in the "3D Movies" folder if you saved them there).'#13#10#13#10 +
           'What the program learned (and your recipes, colour pins, profiles, settings and error reports) is KEPT here:'#13#10#13#10 +
           ExpandConstant('{userdocs}') + '\All In One Cinema 3D Deluxe - Restore'#13#10#13#10 +
           'Installing the program again puts it all back by itself. If you want no traces left, delete that folder yourself.', mbInformation, MB_OK);
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  FreeMB, TotalMB: Cardinal;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    if GetSpaceOnDisk(ExtractFileDrive(WizardDirValue), True, FreeMB, TotalMB) then
      if FreeMB < 25600 then
        Result := MsgBox('The selected drive has less than 25 GB free. All In One Cinema 3D Deluxe needs about 20 GB for its components and all 10 depth models plus space for your 3D movies.'#13#10#13#10'Continue anyway?', mbConfirmation, MB_YESNO) = IDYES;
  end;
end;
