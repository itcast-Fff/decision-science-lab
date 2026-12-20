@echo off
setlocal
cd /d "%~dp0"
set "LAB_THREADS=2"
set "PY=.venv-cpu\Scripts\python.exe"
if not exist "%PY%" (
    py -3.12 -m venv .venv-cpu
    if errorlevel 1 goto fail
)
"%PY%" -m pip install --timeout 120 -r requirements-algorithms.txt
if errorlevel 1 goto fail
"%PY%" -m pip install --timeout 120 --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
if errorlevel 1 goto fail
"%PY%" -m pip check
if errorlevel 1 goto fail
set "MODE=--quick"
if /i "%~1"=="full" set "MODE="
"%PY%" deep_cpu.py both %MODE%
if errorlevel 1 goto fail
"%PY%" -m unittest discover -s algorithm_tests -v
if errorlevel 1 goto fail
if defined MODE (
    echo Single seed complete. See data\experiments.
) else (
    echo Full run complete. See recommender\experiments and sponsored_search\experiments.
)
pause
exit /b 0
:fail
echo Check Python 3.12 x64, the connection and CPU.md for manual steps.
pause
exit /b 1
