# PRONE en datos densos y texto disperso

Proyecto de MGVD sobre la velocidad y calidad de la inicialización de k-means mediante proyecciones unidimensionales. Comparamos PRONE, k-means++, sus variantes con Lloyd y MiniBatch en Song, Census y RCV1.

## Contenido

- `src/` implementa PRONE, las referencias, las métricas y la carga de datos.
- `tests/` contiene las pruebas automatizadas.
- `datos_prueba/` incluye muestras para ejecutar ejemplos sin descargar los conjuntos completos.
- `datos_compartidos/` incluye Census para reproducir los experimentos.
- `final/` contiene los ejecutores, CSV, configuraciones, resúmenes y la figura del barrido.
- `resultados/avance/` conserva las mediciones iniciales de Song.

La presentación y el informe están disponibles en el [repositorio del ramo](https://github.com/Bassmin/ProyectosS2/tree/main/MGVD).

## Instalación

Se utilizó Python 3.13. Desde la raíz, cree un entorno virtual y actívelo.

```sh
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests -q
```

En Windows, active con `venv\Scripts\activate`.

## Ejemplo sin descargas

```sh
python src/experimento.py --dataset rcv1_prueba --ks 4 --semillas 0 --metodos kpp prone prone_lloyd --maxIterLloyd 20 --salida resultados/demo.csv
```

## Resultados y reproducción

Para regenerar los resúmenes y la figura adicional desde los CSV incluidos

```sh
python final/resumen.py
python final/analisis_extra.py
```

Para repetir los experimentos completos, trabaje en una copia independiente para conservar las mediciones publicadas. La descarga requiere varios GB de espacio y la ejecución puede tardar bastante.

```sh
python src/datos.py descargar
mkdir -p final/datos_publicados
mv final/datos final/datos_publicados/datos
mkdir final/datos
mv resultados/avance/song_confirmado.csv resultados/avance/song_publicado.csv
mv resultados/avance/song_confirmado.config.json resultados/avance/song_publicado.config.json
sh final/ejecutar.sh todo
python final/resumen.py
python final/analisis_extra.py
```

El ejecutor permite fases individuales como `texto`, `escala`, `refinar` y `complemento`. Los tiempos dependen del equipo y de la carga. En los CSV, SSE es la suma de distancias cuadráticas, y NMI y ARI miden concordancia con las etiquetas de referencia. RCV1 se evalúa temáticamente sobre noticias con una sola categoría raíz. Véase `final/README.md` para los campos de las tablas.
