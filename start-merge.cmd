@echo off
setlocal
cd /d "%~dp0"
set "merge_python=.venv\Scripts\python.exe"
if not exist "%merge_python%" set "merge_python=..\.venv\Scripts\python.exe"
"%merge_python%" runtime\merge_app.py
if errorlevel 1 pause
