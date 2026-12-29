@echo off
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" tools\record_sample.py samples\ref_voice.wav
