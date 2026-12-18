@echo off
cd /d "%~dp0"
python genesis.py --open %*
if errorlevel 1 pause
