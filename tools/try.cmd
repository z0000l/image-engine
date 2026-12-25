@echo off
rem try.cmd: double click it to try the engine on this PC (see try_pc.py). Needs Python 3.12, 64 bit.
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
py -3.12 -c "" >nul 2>nul
if errorlevel 1 (
  echo Python 3.12 is missing. Windows will now install it from python.org by winget.
  winget install --id Python.Python.3.12 --exact --source winget
)
py -3.12 "%~dp0try_pc.py"
if errorlevel 1 echo Could not start. Close this window and double click try.cmd again.
pause
