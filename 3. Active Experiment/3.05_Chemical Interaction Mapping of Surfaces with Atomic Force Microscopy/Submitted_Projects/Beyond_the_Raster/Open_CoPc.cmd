@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Create the project .venv and install requirements-notebook.txt first.
    pause
    exit /b 1
)
echo Opening CoPc Explorer. Choose Run All in JupyterLab.
echo Keep this window open while exploring. Press Ctrl+C here to stop the server.
".venv\Scripts\python.exe" -m jupyterlab "CoPc_Explorer.ipynb" %*
if errorlevel 1 pause
