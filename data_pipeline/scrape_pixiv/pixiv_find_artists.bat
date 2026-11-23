@echo off
REM Find established human artists from Pixiv's pre-AI monthly rankings (double-click to run).
REM Writes artists_candidates.txt in this folder; copy the lines you want into artists.txt.
REM Needs refresh_token.txt in this folder (get it with pixiv_login.bat).

REM Paths are relative to this .bat, so it works no matter where it is launched from
set "SCRIPT_DIR=%~dp0"
set "PYTHON=%SCRIPT_DIR%..\..\.venv\Scripts\python.exe"

echo =========================================
echo Pixiv: find artists from 2019-2021 rankings
echo =========================================
echo.

"%PYTHON%" "%SCRIPT_DIR%find_artists.py"

echo.
pause
