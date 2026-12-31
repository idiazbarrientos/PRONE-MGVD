"""Experimento acotado y reproducible del avance; no mezcla resultados históricos.

Desde MGVD: python src/avance.py --dataset song --ks 10 50 100
Las mediciones excluyen carga, compilación Numba y evaluación posterior.
"""
import argparse
import csv
import importlib.metadata
import json
import platform
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

import datos
from experimento import ejecutar
from metricas import asignarMasCercano, calidadContraEtiquetas, costoConAsignacion
from prone import prone

METODOS = ['kpp', 'prone', 'kpp_lloyd', 'prone_lloyd', 'minibatch']
CAMPOS = ['dataset','n','d','nnz','k','metodo','semilla','centrosObtenidos',
          'tiempoAlgoritmo','tiempoEvaluacion','tiempoTotalConEvaluacion','tiempoDiagnosticoPropio',
          'costoCercano','costoPropio','nmiCercano','ariCercano','nmiPropio','ariPropio',
          'nEtiquetasValidas','iteraciones','limiteLloyd','rssPicoMB','rssAdicionalMB']


def medir_rss(fn):
    """Pasada aparte para no contaminar tiempos. Pico RSS muestreado cada 2 ms."""
    proceso = psutil.Process()
    base = proceso.memory_info().rss
    pico = [base]
    fin = threading.Event()
    def muestrear():
        while not fin.wait(.002):
            pico[0] = max(pico[0], proceso.memory_info().rss)
    hilo = threading.Thread(target=muestrear, daemon=True)
    hilo.start()
    try:
        resultado = fn()
        pico[0] = max(pico[0], proceso.memory_info().rss)
        del resultado
    finally:
        fin.set()
        hilo.join()
    return pico[0] / 2**20, max(0, pico[0] - base) / 2**20


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['song','rcv1','census'], required=True)
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--ks', type=int, nargs='+', default=[10,50,100])
    ap.add_argument('--semillas', type=int, nargs='+', default=[0,1,2])
    ap.add_argument('--metodos', nargs='+', choices=METODOS, default=METODOS)
    ap.add_argument('--maxIterLloyd', type=int, default=20)
    ap.add_argument('--salida')
    a = ap.parse_args()
    if a.n < 0 or a.maxIterLloyd < 1: ap.error('n >= 0 y maxIterLloyd >= 1')
    salida = Path(a.salida or f'resultados/avance/{a.dataset}.csv')
    salida.parent.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        X,y=datos.cargar(a.dataset)  # Song crudo. RCV1 ya viene en TF-IDF normalizado.
        n_original=X.shape[0]
        if a.n and a.n < X.shape[0]:
            filas=np.sort(np.random.default_rng(12345).choice(X.shape[0], a.n,replace=False))
            X=X[filas]
            y=None if y is None else y[filas]
        if any(k < 1 or k > X.shape[0] for k in a.ks): ap.error('k fuera de rango')
        validas=np.zeros(X.shape[0],dtype=bool) if y is None else y >= 0
        nnz=int(X.nnz) if sp.issparse(X) else int(np.count_nonzero(X))
        config=dict(dataset=a.dataset,n=int(X.shape[0]),nOriginal=int(n_original),d=int(X.shape[1]),nnz=nnz,
                    ks=a.ks,semillas=a.semillas,metodos=a.metodos,maxIterLloyd=a.maxIterLloyd,
                    submuestraSemilla=12345,preprocesamiento='crudo' if a.dataset!='rcv1' else 'TF-IDF L2, CSR float32',
                    hilos=1,python=platform.python_version(),plataforma=platform.platform(),
                    versiones={p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','numba','psutil']})
        ruta_config=salida.with_suffix('.config.json')
        if ruta_config.exists() and json.loads(ruta_config.read_text()) != config:
            raise ValueError('La configuración cambió. Usa otra salida para conservar comparabilidad.')
        ruta_config.write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n')
        # Compilar antes de medir y calentar ambas representaciones.
        prone(X[:min(2000,X.shape[0])],2,0)
        print(json.dumps(config,ensure_ascii=False),flush=True)
        hechas=set()
        if salida.exists():
            with salida.open() as f:
                hechas={(int(r['k']),r['metodo'],int(r['semilla'])) for r in csv.DictReader(f)}
        nueva=not salida.exists()
        with salida.open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=CAMPOS)
            if nueva:w.writeheader()
            for k in a.ks:
                for metodo in a.metodos:
                    for semilla in a.semillas:
                        if (k,metodo,semilla) in hechas:continue
                        centros,medida,propia=ejecutar(metodo,X,k,semilla,a.maxIterLloyd)
                        te=time.perf_counter()
                        fila=dict(dataset=a.dataset,n=X.shape[0],d=X.shape[1],nnz=nnz,k=k,metodo=metodo,semilla=semilla,
                                  centrosObtenidos=centros.shape[0],tiempoAlgoritmo=medida['tiempo'],
                                  nEtiquetasValidas=int(validas.sum()),iteraciones=medida.get('iteraciones',''),limiteLloyd=a.maxIterLloyd)
                        if propia is not None:
                            fila['costoPropio']=costoConAsignacion(X,*propia)
                            if validas.any():
                                q=calidadContraEtiquetas(y[validas],propia[1][validas])
                                fila.update(nmiPropio=q['nmi'],ariPropio=q['ari'])
                        fila["tiempoDiagnosticoPropio"]=time.perf_counter()-te
                        te=time.perf_counter()
                        # La evaluación es común para todos; incluye reasignación original.
                        cc=centros.toarray() if sp.issparse(centros) else centros
                        etiquetas,costo=asignarMasCercano(X,cc)
                        fila['costoCercano']=costo
                        if validas.any():
                            q=calidadContraEtiquetas(y[validas],etiquetas[validas])
                            fila.update(nmiCercano=q['nmi'],ariCercano=q['ari'])
                        fila['tiempoEvaluacion']=time.perf_counter()-te
                        fila['tiempoTotalConEvaluacion']=fila['tiempoAlgoritmo']+fila['tiempoEvaluacion']
                        del centros,cc,propia
                        if semilla==a.semillas[0]:
                            fila['rssPicoMB'],fila['rssAdicionalMB']=medir_rss(lambda:ejecutar(metodo,X,k,semilla,a.maxIterLloyd))
                        w.writerow(fila);f.flush()
                        print(f"{a.dataset} n={X.shape[0]} k={k} {metodo} s={semilla} t={fila['tiempoAlgoritmo']:.4f}s eval={fila['tiempoEvaluacion']:.4f}s costo={costo:.5g}",flush=True)

if __name__=='__main__':main()
