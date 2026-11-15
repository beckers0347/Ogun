@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

REM 1. Virtual Environment Bootstrap
if not exist ".venv\Scripts\python.exe" (
    echo [*] Creating virtual environment .venv...
    py -3.12 -m venv .venv 2>nul
    if errorlevel 1 (
        python -m venv .venv
    )
)

REM 2. Pip Requirement Timestamp Cache
set "STAMP=.venv\.pip_stamp"
set "REQ=requirements.txt"
set "NEED_INSTALL=0"

if not exist "!STAMP!" (
    set "NEED_INSTALL=1"
) else (
    REM reinstall only when the requirements file is NEWER than the stamp written after the last install
    powershell -NoProfile -Command "if ((Get-Item -LiteralPath '!REQ!').LastWriteTimeUtc -gt (Get-Item -LiteralPath '!STAMP!').LastWriteTimeUtc) { exit 1 } else { exit 0 }"
    if errorlevel 1 set "NEED_INSTALL=1"
)

if "!NEED_INSTALL!"=="1" (
    echo [*] Installing dependencies from !REQ!...
    ".venv\Scripts\python.exe" -m pip install -r "!REQ!"
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        exit /b !errorlevel!
    )
    type nul > "!STAMP!"
)

REM 3. Execution Environment
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%~dp0"
if not defined OLLAMA_FLASH_ATTENTION set "OLLAMA_FLASH_ATTENTION=1"
if not defined OLLAMA_KV_CACHE_TYPE set "OLLAMA_KV_CACHE_TYPE=q8_0"
if not defined OLLAMA_NUM_PARALLEL set "OLLAMA_NUM_PARALLEL=1"
if not defined OLLAMA_MAX_LOADED_MODELS set "OLLAMA_MAX_LOADED_MODELS=2"
REM 2 = the GPU model plus the small CPU chat model used while the GPU is busy (no reload, nothing evicted)

REM 4. Start Ollama if it isn't running (started from here it also picks up the OLLAMA_* settings above)
set "OLLAMA_URL=http://127.0.0.1:11434/api/version"
curl -s -m 3 -o nul "!OLLAMA_URL!" >nul 2>&1
if errorlevel 1 (
    set "OLLAMA_EXE="
    for /f "delims=" %%I in ('where ollama 2^>nul') do if not defined OLLAMA_EXE set "OLLAMA_EXE=%%I"
    if not defined OLLAMA_EXE if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
    if defined OLLAMA_EXE (
        echo [*] Starting Ollama in the background...
        REM Hidden and detached: it keeps running after Ogun closes (log: %TEMP%\ollama_serve.log)
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath $env:OLLAMA_EXE -ArgumentList 'serve' -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:TEMP 'ollama_serve_out.log') -RedirectStandardError (Join-Path $env:TEMP 'ollama_serve.log')"
        for /l %%N in (1,1,30) do (
            curl -s -m 2 -o nul "!OLLAMA_URL!" >nul 2>&1
            if not errorlevel 1 goto :ollama_ready
            REM ~1 s pause; timeout.exe refuses to run without a real console (this script runs hidden)
            ping -n 2 127.0.0.1 >nul
        )
        echo [!] Ollama did not answer within 30 seconds.
    ) else (
        echo [!] Ollama is not installed or not on PATH - https://ollama.com/download
    )
)
:ollama_ready

".venv\Scripts\python.exe" main.py %*
set "EXITCODE=%errorlevel%"

exit /b %EXITCODE%
