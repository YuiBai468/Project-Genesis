@echo off
cd /d "%~dp0"
python genesis.py --resume stress\state.pt --open
if errorlevel 1 pause
