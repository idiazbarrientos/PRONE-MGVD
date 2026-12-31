#!/usr/bin/env sh
set -e
cd "$(dirname "$0")"

if [ -x venv/bin/python ]; then PY=venv/bin/python; elif [ -x venv/Scripts/python.exe ]; then PY=venv/Scripts/python.exe; else
    echo "[1/4] Creando el entorno venv"
    python3 -m venv venv 2>/dev/null || python -m venv venv
    if [ -x venv/bin/python ]; then PY=venv/bin/python; else PY=venv/Scripts/python.exe; fi
fi

echo "[2/4] Instalando dependencias"
$PY -m pip install -q --upgrade pip
$PY -m pip install -q -r requirements.txt

echo "[3/4] Descargando y preparando datos (solo lo que falte)"
$PY src/datos.py descargar "$@"

echo "[4/4] Pruebas"
$PY -m pytest tests -q

echo
echo "Listo."
