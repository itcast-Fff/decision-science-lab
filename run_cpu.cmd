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
"%PY%" algorithms.py both
if errorlevel 1 goto fail
"%PY%" -m unittest discover -s algorithm_tests -v
if errorlevel 1 goto fail
"%PY%" -m recommender.retrieve --user 42
if errorlevel 1 goto fail
"%PY%" -m sponsored_search.score
if errorlevel 1 goto fail
echo Done. See recommender\results and sponsored_search\results.
pause
exit /b 0
:fail
echo Check Python 3.12 x64, the connection and CPU.md for manual steps.
pause
exit /b 1
