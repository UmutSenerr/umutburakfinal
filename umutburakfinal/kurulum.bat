@echo off
chcp 65001 >nul
cd /d "%~dp0"
title CV Matcher Kurulum
set "VENV=%USERPROFILE%\.venvs\cvfinal"
echo Python ortami: %VENV%
if not exist "%VENV%\Scripts\python.exe" py -3.12 -m venv "%VENV%" || goto hata
"%VENV%\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto hata
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt || goto hata
cd frontend
call npm ci || goto hata
call npm run build || goto hata
echo.
echo Kurulum tamam. Simdi baslat.bat dosyasini calistir.
pause
exit /b 0
:hata
echo.
echo HATA: Kurulum tamamlanamadi. Yukaridaki mesaja bak.
pause
exit /b 1
