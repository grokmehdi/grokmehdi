@echo off
setlocal
set "APP_DIR=%~dp0"
set "TARGET=%APP_DIR%start-avatar.bat"
set "ICON=%APP_DIR%public\favicon.ico"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut([IO.Path]::Combine([Environment]::GetFolderPath('Desktop'), 'Avatar 3D.lnk')); $s.TargetPath = '%TARGET%'; $s.WorkingDirectory = '%APP_DIR%'; if (Test-Path '%ICON%') { $s.IconLocation = '%ICON%' }; $s.WindowStyle = 7; $s.Description = '3D Persian Talking Avatar'; $s.Save()"

echo Desktop shortcut "Avatar 3D" created successfully.
pause
