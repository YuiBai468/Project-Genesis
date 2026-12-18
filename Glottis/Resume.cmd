@echo off
cd /d "%~dp0"
python genesis.py --resume fresh\state.pt --open
if errorlevel 1 pause
