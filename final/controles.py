"""Controles de escala, proyección y presupuesto de Lloyd."""
import csv
import sys
from pathlib import Path
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import datos
from experimento import ejecutar
from metricas import costoMasCercano
from prone import prone


def control(out, nombre, x, metodos, limites=(20,)):
    prone(x[:2000], 2)
    for metodo in metodos:
        for limite in limites:
            for s in range(5):
                c, info, _ = ejecutar(metodo, x, 10, s, limite)
                out.writerow([nombre, len(x), metodo, limite, s, info['tiempo'],
                              costoMasCercano(x, c), info.get('iteraciones', '')])
            print(nombre, metodo, limite, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1), (ROOT/'final/datos/controles.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('serie,n,metodo,limite,semilla,segundos,sse,iteraciones'.split(','))
        x = datos.cargarSong()
        for serie, matriz in [('song',x), ('song_z',datos.estandarizar(x))]:
            control(out, serie, matriz, ['kpp','prone','prone_varianza','prone_covarianza'])
        control(out, 'song_prueba', datos.cargarPrueba('song')[0],
                ['kpp_lloyd','prone_lloyd'], (20,300))
        del x, matriz
        control(out, 'census', datos.cargarCensus(), ['kpp','prone','prone_varianza','prone_covarianza'])
