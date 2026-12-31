@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (set PYTHON=py -3) else (set PYTHON=python)

if not exist venv\Scripts\python.exe (
    echo [1/4] Creando el entorno venv
    %PYTHON% -m venv venv || goto error
) else (
    echo [1/4] El entorno venv ya existe
)

echo [2/4] Instalando dependencias
venv\Scripts\python -m pip install -q --upgrade pip || goto error
venv\Scripts\python -m pip install -q -r requirements.txt || goto error

echo [3/4] Descargando y preparando datos (solo lo que falte)
venv\Scripts\python src\datos.py descargar %* || goto error

echo [4/4] Pruebas
venv\Scripts\python -m pytest tests -q || goto error

echo.
echo Listo.
exit /b 0

:error
echo.
echo Fallo el paso anterior. Si fue una descarga, volver a ejecutar preparar.bat: continua donde quedo.
exit /b 1
