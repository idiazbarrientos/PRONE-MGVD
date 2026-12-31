PRONE: clustering por proyecciones unidimensionales (proyecto MGVD 2026)

INSTALACION (Python 3.13)
  preparar.bat  (Windows)  o  sh preparar.sh  (Linux/Mac): crea el entorno,
  instala, descarga los datos que falten y corre las pruebas.
  A mano: python -m venv venv; instalar requirements-avance.txt con su pip.

PRUEBAS
  python -m pytest tests -q

EJEMPLO CON DATOS DE PRUEBA (sin descargas)
  python src/experimento.py --dataset rcv1_prueba --ks 4 --semillas 0 1 --metodos kpp prone prone_lloyd --salida resultados/prueba.csv

RESULTADOS DEL INFORME
  Ver final/README.md (mediciones, controles, resumen y figuras).

ESTRUCTURA
  src/prone.py         PRONE (siembra k-means++ en 1D con arbol, numba)
  src/referencias.py   k-means++, Lloyd, mini-batch
  src/metricas.py      costo k-means, NMI, ARI
  src/datos.py         descarga y preparacion de datos
  src/avance.py        ejecutor de la serie principal
  src/experimento.py   ejecutor general
  src/memoria.py       memoria adicional (tracemalloc)
  src/demo_prone.py    ejemplo pequeno
  final/               controles, resumen de CSV y figuras del informe
  tests/               pruebas
  datos_prueba/        subconjuntos pequenos
  datos_compartidos/   Census completo comprimido
