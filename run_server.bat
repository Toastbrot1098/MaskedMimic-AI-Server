@echo off
cd /d "%~dp0"
set HF_HUB_DISABLE_XET=1
set HF_HOME=%~dp0models\hf
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
if /i "%1"=="chatterbox" (
  "%~dp0venv-cb\Scripts\python.exe" -m server.main
) else (
  "%~dp0venv\Scripts\python.exe" -m server.main
)