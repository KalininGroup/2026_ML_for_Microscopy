@echo off
setlocal EnableExtensions
title KikuchiAlign
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "VENV=%LOCALAPPDATA%\KikuchiAlign\venv"
set "PY=%VENV%\Scripts\python.exe"
rem Same package list as at the last installation: start. Otherwise install what is new.
fc "requirements.txt" "%VENV%\installed.txt" >nul 2>&1 && goto run
echo Installing the needed packages. This needs internet access and can take a few minutes.
if exist "%PY%" goto install
set "BASE="
for %%V in (3.13 3.12 3.11) do if not defined BASE (
  py -%%V -c "import sys" >nul 2>&1 && set "BASE=py -%%V"
)
if not defined BASE for %%P in ("%USERPROFILE%\miniforge3\python.exe" "%USERPROFILE%\anaconda3\python.exe") do if not defined BASE (
  if exist %%P %%P -c "import sys; sys.exit(not (3,11) <= sys.version_info[:2] <= (3,13))" >nul 2>&1 && set "BASE=%%P"
)
if not defined BASE (
  echo Python 3.11, 3.12 or 3.13 was not found. Install it from https://www.python.org/downloads/
  pause
  exit /b 1
)
%BASE% -m venv "%VENV%"
if errorlevel 1 goto failed
:install
"%PY%" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 goto offline
"%PY%" main.py --check
if errorlevel 1 goto failed
copy /y requirements.txt "%VENV%\installed.txt" >nul
:run
if "%~1"=="--console" (
  "%VENV%\Scripts\python.exe" main.py
  pause
  exit /b
)
start "" "%VENV%\Scripts\pythonw.exe" "%~dp0main.py"
exit /b 0
:offline
if not exist "%VENV%\installed.txt" goto failed
echo The new packages could not be installed. The program starts without TEM-view. Try again later with internet access.
pause
goto run
:failed
echo Setup did not finish. The messages above show the reason. Start this file again to retry.
pause
exit /b 1
