@echo off
setlocal
set "sync_python=python"
if exist "%~dp0.venv\Scripts\python.exe" set "sync_python=%~dp0.venv\Scripts\python.exe"
"%sync_python%" "%~dp0sync_to_github.py" %*
set "sync_exit=%ERRORLEVEL%"
pause
exit /b %sync_exit%
