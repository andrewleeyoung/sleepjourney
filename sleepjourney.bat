@echo off
rem sleepjourney command launcher. Example:
rem   sleepjourney.bat poc "Appalachian midnight flight over the Blue Ridge"
setlocal
set "SJCONF=%LOCALAPPDATA%\sleepjourney\config.json"
if not exist "%SJCONF%" (
  echo sleepjourney is not set up yet. Run setup.bat first.
  exit /b 1
)
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "(Get-Content -Raw $env:SJCONF | ConvertFrom-Json).root"`) do set "SJROOT=%%P"
set "SJPY=%SJROOT%\venv\Scripts\python.exe"
set "PYTHONPATH=%~dp0"
"%SJPY%" -m pip install -q --disable-pip-version-check -r "%~dp0requirements.txt"
"%SJPY%" -m sleepjourney %*
