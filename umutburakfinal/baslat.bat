@echo off
chcp 65001 >nul
cd /d "%~dp0"
title CV Matcher
set "PY=%USERPROFILE%\.venvs\cvfinal\Scripts\python.exe"
if not exist "%PY%" goto kurulum
if not exist "frontend\dist\index.html" goto kurulum

REM CV duzeltme icin yerel dil modeli (kapaliysa acilir)
curl -s -o nul http://127.0.0.1:11434/api/tags || (where ollama >nul 2>nul && start "Ollama" /min ollama serve)

echo Sunucu baslatiliyor, tarayici birazdan acilacak...
start "CV Matcher Sunucu" "%PY%" -m uvicorn src.api.main:app --port 8010
set /a tries=0
:bekle
timeout /t 2 /nobreak >nul
curl -s -o nul http://127.0.0.1:8010/status && goto hazir
set /a tries+=1
if %tries% lss 45 goto bekle
echo Sunucu baslamadi. "CV Matcher Sunucu" penceresindeki hataya bak.
pause
exit /b 1
:hazir
start "" http://127.0.0.1:8010
echo Hazir: http://127.0.0.1:8010  (kapatmak icin sunucu penceresini kapat)
timeout /t 5 >nul
exit /b 0
:kurulum
echo Once kurulum.bat dosyasini calistir.
pause
exit /b 1
