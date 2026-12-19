@echo off
setlocal
cd /d "%~dp0"
title Kikuchi Workbench

rem The first Python that has all needed packages is used.
set "NEED=import numpy, scipy, tifffile, PIL, tornado"
for %%P in (
  "%~dp0.venv\Scripts\python.exe"
  "%~dp0..\.venv\Scripts\python.exe"
  "%USERPROFILE%\anaconda3\python.exe"
  "%USERPROFILE%\miniconda3\python.exe"
  "%ProgramData%\anaconda3\python.exe"
  "%ProgramData%\miniconda3\python.exe"
) do if exist %%P (
  %%P -c "%NEED%" >nul 2>nul && set "PY=%%~P" && goto run
)
for %%P in (python.exe py.exe) do (
  %%P -c "%NEED%" >nul 2>nul && set "PY=%%P" && goto run
)

echo No Python with the needed packages was found.
echo.
echo Install Python 3.10 or newer, open a command window in this folder and run:
echo     python -m pip install -r requirements.txt
echo Then start this file again.
echo.
pause
exit /b 1

:run
"%PY%" -m workbench --open %*
if errorlevel 1 (
  echo.
  echo The program stopped with an error. The reason is shown above.
  pause
)
