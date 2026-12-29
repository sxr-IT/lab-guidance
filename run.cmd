@echo off
rem %~dp0 = launcher folder, %* = all command-line arguments. See READING.md.
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
chcp 65001 >nul
"D:\Anaconda\python.exe" "%~dp0run_pipeline.py" demo %*
if errorlevel 1 (pause & exit /b 1)
if "%~1"=="" start "" "%~dp0output\detection\results\index.html"
