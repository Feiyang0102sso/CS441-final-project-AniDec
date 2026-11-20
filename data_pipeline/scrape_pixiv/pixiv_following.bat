@echo off
REM Print the artists your Pixiv account follows, in artists.txt format (double-click to run).
REM Needs refresh_token.txt in this folder (get it with pixiv_login.bat).
REM Copy the lines you want into artists.txt.

REM Paths are relative to this .bat, so it works no matter where it is launched from
set "SCRIPT_DIR=%~dp0"
set "PYTHON=%SCRIPT_DIR%..\..\.venv\Scripts\python.exe"

echo =========================================
echo Pixiv: list followed artists
echo =========================================
echo Copy the lines you want into: %SCRIPT_DIR%artists.txt
echo.

"%PYTHON%" "%SCRIPT_DIR%scrape_pixiv_real.py" following

echo.
pause
