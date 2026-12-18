@echo off
cd /d "%~dp0"
python genesis.py --resume observed\state.pt --open
if errorlevel 1 pause
