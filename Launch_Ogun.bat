@echo off
rem Double-click to open the Ogun desktop app. Uses pythonw so no console window stays open.
cd /d "%~dp0"

where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw -m ogun.ui
    exit /b 0
)
where pyw >nul 2>nul
if %errorlevel%==0 (
    start "" pyw -3 -m ogun.ui
    exit /b 0
)

rem No windowless Python found: run with a console so errors stay visible.
python -m ogun.ui
if errorlevel 1 (
    echo.
    echo Ogun could not start. Install Python 3.10+ from https://www.python.org and tick "Add to PATH".
    pause
)
