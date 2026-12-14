@echo off
setlocal
cd /d "%~dp0" || goto fail
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" py -3.12 -m venv .venv
if not exist "%PY%" goto fail
"%PY%" -c "import tkinter,sys; assert sys.version_info >= (3,11) and sys.maxsize > 2**32" || goto fail
"%PY%" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 || goto fail
"%PY%" -m pip install -r requirements-windows.txt || goto fail
"%PY%" -c "import torch; from transformers import Qwen3ForCausalLM; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable - check the NVIDIA driver before training.')" || goto fail
echo Setup finished. Open start.cmd.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.12 x64, tkinter and the messages above.
pause
exit /b 1
