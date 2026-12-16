@echo off
rem sleepjourney setup launcher. Runs setup\setup.ps1 with a one-time execution policy bypass.
rem Pass options through, for example:  setup.bat -CheckOnly
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\setup.ps1" %*
echo.
pause
