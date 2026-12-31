"""Controles complementarios de la propuesta. Ejecutar desde MGVD."""
import csv
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from sklearn.cluster import kmeans_plusplus
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / 'src'))
import datos
from metricas import asignarMasCercano, calidadContraEtiquetas, costoConAsignacion
from referencias import kmeansPlusPlus
from prone import prone


def siembras(out, nombre, x, ks):
    prone(x[:2000], 2)
    for k in ks:
        for s in range(5):
            for m in ['kpp', 'prone'] + (['sklearn'] if k == 10 else []):
                t = perf_counter()
                propio = ''
                if m == 'prone':
                    z = prone(x, k, s)
                    c = z['centros']
                elif m == 'kpp':
                    c = kmeansPlusPlus(x, k, s)
                else:
                    c, _ = kmeans_plusplus(x, k, random_state=s, n_local_trials=1)
                segundos = perf_counter()-t
                _, costo = asignarMasCercano(x, c)
                if m == 'prone':
                    propio = costoConAsignacion(x, c, z['asignacion'])
                    assert costo <= propio * 1.00001
                out.writerow([nombre, len(x), k, s, m, len(c), segundos, costo, propio, '', ''])
        print(nombre, len(x), k, flush=True)


def proyecciones(out):
    x, y = datos.cargar('rcv1')
    ix = np.sort(np.random.default_rng(12345).choice(x.shape[0], 100000, replace=False))
    x, y = x[ix], y[ix]
    validas = y >= 0
    prone(x[:2000], 2)
    for s in range(5):
        mejor = np.inf
        tiempo = 0
        for j in range(4):
            t = perf_counter()
            z = prone(x, 4, s + 5*j)
            labels, costo = asignarMasCercano(x, z['centros'].toarray())
            if costo < mejor:
                mejor, elegidas = costo, labels
            tiempo += perf_counter()-t
            if j+1 in (1, 2, 4):
                q = calidadContraEtiquetas(y[validas], elegidas[validas])
                out.writerow(['rcv1', x.shape[0], 4, s, f'prone_{j+1}', 4,
                              tiempo, mejor, '', q['nmi'], q['ari']])


if __name__ == '__main__':
    with threadpool_limits(limits=1), (BASE/'datos/complemento.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow('serie n k semilla metodo centros segundos sse propio nmi ari'.split())
        proyecciones(out)
        x = datos.cargarCensus()
        for n in [10000,100000,400000]:
            ix = np.sort(np.random.default_rng(12345).choice(len(x), n, replace=False))
            siembras(out, 'census', x[ix], [10,50])
        del x
        for nombre in ['song','census']:
            siembras(out, nombre+'_prueba', datos.cargarPrueba(nombre)[0],
                     [10,25,50,100,250,500,1000,2500,5000])
