@echo off
title Pro Quant Trading Bot
color 0A

echo ==========================================
echo        INITIALISATION DU BOT SMC
echo ==========================================
echo.

:: Se déplacer dans le dossier du script puis dans le dossier bot
cd /d "%~dp0bot"

echo [*] Verification et installation des dependances Python...
python -m pip install -r requirements.txt

echo.
echo [*] Lancement du Bot et du Serveur API...
python main.py

pause
