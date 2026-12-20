@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv-cpu\Scripts\python.exe"
set "PYTHONUTF8=1"
if not exist "%PY%" (
    py -3.12 -m venv .venv-cpu
    if errorlevel 1 goto fail
)
"%PY%" -m pip install --timeout 120 -r requirements.txt
if errorlevel 1 goto fail
if /i "%~1"=="live" (
    "%PY%" -m pip install --timeout 120 -r metric_lens\requirements.txt
    if errorlevel 1 goto fail
    "%PY%" run_agent.py --live
) else (
    "%PY%" run_agent.py
)
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python 3.12 x64 and the connection. See journey\README.md.
pause
exit /b 1
