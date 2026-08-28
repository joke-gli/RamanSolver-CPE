@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=%~1"
if "%PYTHON_EXE%"=="" set "PYTHON_EXE=python"
"%PYTHON_EXE%" -m raman_solver gui
exit /b %ERRORLEVEL%
