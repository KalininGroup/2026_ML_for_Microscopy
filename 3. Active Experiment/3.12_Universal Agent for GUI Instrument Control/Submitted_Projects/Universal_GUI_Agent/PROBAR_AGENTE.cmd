@echo off
rem Arranca el simulador del SEM, abre el navegador a la vista y pasa el test del reto con nuestro agente (unos 10-15 minutos).
rem Otros microscopios:  PROBAR_AGENTE.cmd tem200   o   PROBAR_AGENTE.cmd tem300
set "H=%~dp0"
set "G=%~1"
if "%G%"=="" set "G=sem"
set "PYTHONPATH=%H%MLM3_Challenges"
set "EDMORE=%H%EDMORE"
set "PLAYWRIGHT_BROWSERS_PATH=%H%.browsers"
set "PYTHONUTF8=1"
cd /d "%H%agente"
"%H%.venv\Scripts\python.exe" banco.py my_agent.py --guis %G% --show --out runs\demo
if "%~2"=="" pause
