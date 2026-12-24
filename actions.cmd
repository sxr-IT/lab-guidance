@echo off
setlocal
"D:\Anaconda\python.exe" -B -X utf8 "%~dp0run_pipeline.py" actions %*
exit /b %errorlevel%
