@echo off
rem install.cmd: build the engine's Python environment (engine\.venv) on a Windows PC. Needs Python 3.12, 64 bit.
rem   tools\install.cmd [--dry-run] [--build NAME]      (see install_pc.py, which any Python 3.12 can also start by itself)
setlocal
set PYTHONUTF8=1
py -3.12 -c "" >nul 2>nul
if not errorlevel 1 (
  py -3.12 "%~dp0install_pc.py" %*
  exit /b
)
python -c "" >nul 2>nul
if not errorlevel 1 (
  python "%~dp0install_pc.py" %*
  exit /b
)
echo Python 3.12 not found. Install it with:  winget install Python.Python.3.12
exit /b 1
