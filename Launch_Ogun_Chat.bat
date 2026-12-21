@echo off
rem Double-click to open the Ogun ChatBot desktop app.
cd /d "%~dp0"

where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw -m ogun.ui.chat_app
    exit /b 0
)
where pyw >nul 2>nul
if %errorlevel%==0 (
    start "" pyw -3 -m ogun.ui.chat_app
    exit /b 0
)

python -m ogun.ui.chat_app
if errorlevel 1 (
    echo.
    echo Ogun Chat could not start. Install Python 3.10+ from https://www.python.org.
    pause
)
