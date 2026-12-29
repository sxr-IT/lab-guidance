@echo off
rem %~dp0 = launcher folder, %* = all command-line arguments. See READING.md.
setlocal
"D:\Anaconda\python.exe" -B -X utf8 "%~dp0run_pipeline.py" actions %*
exit /b %errorlevel%
