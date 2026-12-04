@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_benchmarks.ps1" %*
exit /b %ERRORLEVEL%
