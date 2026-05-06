@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found at ".venv".
  echo Create it first with:
  echo   python -m venv .venv
  exit /b 1
)
if exist "frade detection\app.py" (
  echo Starting Flask server...
  call ".venv\Scripts\activate.bat"
  if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" (
    start "" "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" "http://127.0.0.1:5000"
  ) else if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" (
    start "" "%ProgramFiles%\Google\Chrome\Application\chrome.exe" "http://127.0.0.1:5000"
  ) else if exist "%LocalAppData%\Google\Chrome\Application\chrome.exe" (
    start "" "%LocalAppData%\Google\Chrome\Application\chrome.exe" "http://127.0.0.1:5000"
  ) else (
    start "" "http://127.0.0.1:5000"
  )
  cd /d "%~dp0frade detection"
  python app.py
) else (
  echo Cannot find frade detection\app.py
  exit /b 1
)
endlocal
