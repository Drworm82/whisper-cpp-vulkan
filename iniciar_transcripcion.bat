@echo off
cd /d "%~dp0"

echo Iniciando transcripcion...
echo.

python transcribir.py

echo.
echo La transcripcion termino.
pause