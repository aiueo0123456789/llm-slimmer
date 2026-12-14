@echo off
setlocal
cd /d "%~dp0"
set "chat_python=.venv\Scripts\python.exe"
if not exist "%chat_python%" set "chat_python=..\.venv\Scripts\python.exe"
"%chat_python%" runtime\chat_app.py
if errorlevel 1 pause
