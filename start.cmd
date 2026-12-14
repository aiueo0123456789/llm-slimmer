@echo off
setlocal
cd /d "%~dp0"
set "app_python=.venv\Scripts\python.exe"
if not exist "%app_python%" set "app_python=..\.venv\Scripts\python.exe"
"%app_python%" runtime\launcher.py
if errorlevel 1 pause
