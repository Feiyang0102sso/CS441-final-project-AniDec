@echo off
REM Get a Pixiv refresh token with pixiv_auth.py (double-click to run).
REM It only prints the token; save it into refresh_token.txt in this folder yourself.

REM Paths are relative to this .bat, so it works no matter where it is launched from
set "SCRIPT_DIR=%~dp0"
set "PYTHON=%SCRIPT_DIR%..\..\.venv\Scripts\python.exe"

echo =========================================
echo Pixiv login: get a refresh token
echo =========================================
echo 1. A browser tab opens the Pixiv login page.
echo 2. In that tab press F12, open "Network", tick "Preserve log", filter: callback?
echo 3. Log in, then click the "callback?state=...&code=..." request and copy the code value.
echo 4. Paste the code below and press Enter. Be quick: the code expires in seconds.
echo 5. Copy the printed refresh_token into:
echo    %SCRIPT_DIR%refresh_token.txt
echo.

"%PYTHON%" "%SCRIPT_DIR%pixiv_auth.py" login

echo.
pause
