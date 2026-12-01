@echo off
setlocal
set "CK_RESOLVE=%~1"
if "%CK_RESOLVE%"=="" if exist "%ProgramFiles%\Blackmagic Design\DaVinci Resolve\Resolve.exe" (
    set "CK_RESOLVE=%ProgramFiles%\Blackmagic Design\DaVinci Resolve\Resolve.exe"
)
if "%CK_RESOLVE%"=="" if exist "%LOCALAPPDATA%\Programs\Blackmagic Design\DaVinci Resolve\Resolve.exe" (
    set "CK_RESOLVE=%LOCALAPPDATA%\Programs\Blackmagic Design\DaVinci Resolve\Resolve.exe"
)
if "%CK_RESOLVE%"=="" (
    echo Resolve.exe not found in default locations. Pass its full path as the first argument.
    exit /b 1
)
if not exist "%CK_RESOLVE%" (
    echo Resolve.exe not found: "%CK_RESOLVE%"
    exit /b 1
)
tasklist /NH /FI "IMAGENAME eq Resolve.exe" 2>nul | find /I "Resolve.exe" >nul
if not errorlevel 1 (
    echo Close Resolve first so it can load CorridorKey Native at startup.
    exit /b 1
)
set "OFX_PLUGIN_PATH=%~dp0ofx;%CommonProgramFiles%\OFX\Plugins;%OFX_PLUGIN_PATH%"
for %%I in ("%CK_RESOLVE%") do start "" /D "%%~dpI" "%CK_RESOLVE%"
