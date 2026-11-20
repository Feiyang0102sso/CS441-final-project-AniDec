@echo off
REM Download human-drawn works of the artists in artists.txt (double-click to run).
REM Needs refresh_token.txt in this folder (get it with pixiv_login.bat).
REM Safe to re-run: works already downloaded are skipped.

REM Paths are relative to this .bat, so it works no matter where it is launched from
set "SCRIPT_DIR=%~dp0"
set "PYTHON=%SCRIPT_DIR%..\..\.venv\Scripts\python.exe"

echo =========================================
echo Pixiv: download real (human-drawn) works
echo =========================================
echo Artist list: %SCRIPT_DIR%artists.txt
echo.

"%PYTHON%" "%SCRIPT_DIR%scrape_pixiv_real.py" download

echo.
pause
