@echo off
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Не удалось установить зависимости.
  pause
  exit /b 1
)
python main.py
if errorlevel 1 pause
