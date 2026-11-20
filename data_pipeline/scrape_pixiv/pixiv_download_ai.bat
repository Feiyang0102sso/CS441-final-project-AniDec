@echo off
REM Download AI-generated works (Pixiv AI flag) found by tag search (double-click to run).
REM Search words and generator hints live in pixiv_lists.py; limits are at the top of scrape_pixiv_ai.py.
REM Needs refresh_token.txt in this folder (get it with pixiv_login.bat).
REM Safe to re-run: works already downloaded are skipped, and it stops at the target total.

REM Paths are relative to this .bat, so it works no matter where it is launched from
set "SCRIPT_DIR=%~dp0"
set "PYTHON=%SCRIPT_DIR%..\..\.venv\Scripts\python.exe"

echo =========================================
echo Pixiv: download AI-generated works
echo =========================================
echo.

"%PYTHON%" "%SCRIPT_DIR%scrape_pixiv_ai.py"

echo.
pause
