@echo off
rem Run Python inside the organizers' pinned environment, from the repo root.
rem   py.cmd scripts\phase0_explore.py
rem   py.cmd -m jupyterlab
call "%~dp0data\challenge_3_10\setup_env.cmd" python %*
