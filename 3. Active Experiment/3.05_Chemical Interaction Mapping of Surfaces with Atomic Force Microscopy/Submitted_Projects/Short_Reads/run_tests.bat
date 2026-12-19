@echo off
rem Run the full test suite and save the output so Claude can read it.
cd /d "%~dp0"
if not exist logs mkdir logs
echo Running tests... output goes to logs\test_output.txt
.venv\Scripts\python.exe -m unittest discover -v > logs\test_output.txt 2>&1
set RC=%ERRORLEVEL%
echo Exit code: %RC% >> logs\test_output.txt
echo Done. Exit code %RC% (0 = all passed). Tell Claude the tests finished.
pause
