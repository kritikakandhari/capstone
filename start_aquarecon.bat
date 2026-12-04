@echo off
REM One-command local launcher (Windows). Double-click or run from a terminal.
REM Starts API (:8000) + web (:5173) on this laptop with the real demo reconstruction, opens the browser. No GPU, no cloud, no cost.
REM Options: start_aquarecon.bat nodemo      -> do not seed the demo account
REM          start_aquarecon.bat depth       -> also install torch+transformers for depth maps (large download)
cd /d "%~dp0"
set ARGS=--open
if /i not "%1"=="nodemo" set ARGS=%ARGS% --demo
if /i "%1"=="depth" set ARGS=%ARGS% --depth
if /i "%2"=="depth" set ARGS=%ARGS% --depth
if /i "%1"=="cpu" set ARGS=%ARGS% --demo --cpu-enhance
where node >nul 2>nul || (echo Node.js 18+ is required: https://nodejs.org & pause & exit /b 1)
if exist backend\.venv\Scripts\python.exe (set PY=backend\.venv\Scripts\python.exe) else (set PY=py -3.11)
%PY% run_local.py %ARGS%
pause
