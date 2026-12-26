@echo off
cd /d "%~dp0"
title Neuron Cracker studio (close this window to stop it)
powershell -NoProfile -ExecutionPolicy Bypass -File studio\running.ps1
if errorlevel 3 (pause & exit /b)
if errorlevel 2 exit /b
echo Starting the studio. Your browser will open in a few seconds.
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){try{Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8770/ -TimeoutSec 1|Out-Null;Start-Process http://127.0.0.1:8770/;break}catch{Start-Sleep 1}}"
".venv\Scripts\python.exe" studio\server.py
pause
