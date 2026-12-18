@echo off
cd /d "%~dp0"
python genesis.py --open --config p40-q8.json --record 100 --save-every 5000
if errorlevel 1 pause
