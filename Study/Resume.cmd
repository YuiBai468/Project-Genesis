@echo off
cd /d "%~dp0"
python ..\Genesis\genesis.py --resume state12000.pt --open
if errorlevel 1 pause
