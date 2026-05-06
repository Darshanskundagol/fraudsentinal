@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found at ".venv".
  echo Create it first with:
  echo   python -m venv .venv
  exit /b 1
)
call ".venv\Scripts\activate.bat"
cd /d "%~dp0frade detection"
python app.py
endlocal
