import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import datos
from memoria import MedidorMemoria
from metricas import asignarMasCercano, calidadContraEtiquetas, costoConAsignacion
from prone import prone
from referencias import kmeansPlusPlus, lloyd, miniBatch

CAMPOS = [
    "dataset", "n", "k", "metodo", "semilla", "tiempo", "tiempoSiembra",
    "costo", "costoAsignacionPropia", "iteraciones", "nmi", "ari", "memoriaMB", "maquina",
]
DATASETS = ["song", "song_crudo", "census", "rcv1", "song_prueba", "song_crudo_prueba", "census_prueba", "rcv1_prueba"]
METODOS = ["kpp", "kpp_lloyd", "minibatch", "prone", "prone_lloyd", "prone_varianza", "prone_covarianza"]


def evaluar(X, centros, etiquetas):
    if sp.issparse(centros):
        centros = centros.toarray() if centros.shape[0] * centros.shape[1] < 2e8 else centros
    asignacion, costo = asignarMasCercano(X, centros)
    fila = {"costo": costo}
    if etiquetas is not None:
        validas = etiquetas >= 0
        fila.update(calidadContraEtiquetas(etiquetas[validas], asignacion[validas]))
    return fila


def ejecutar(metodo, X, k, semilla, maxIterLloyd):
    fila = {}
    asignacionPropia = None
    if metodo == "kpp":
        t0 = time.perf_counter()
        centros = kmeansPlusPlus(X, k, semilla)
        fila["tiempo"] = fila["tiempoSiembra"] = time.perf_counter() - t0
    elif metodo == "kpp_lloyd":
        t0 = time.perf_counter()
        inicial = kmeansPlusPlus(X, k, semilla)
        fila["tiempoSiembra"] = time.perf_counter() - t0
        centros, iteraciones, _ = lloyd(X, inicial, maxIterLloyd, semilla=semilla)
        fila["tiempo"] = time.perf_counter() - t0
        fila["iteraciones"] = iteraciones
    elif metodo == "minibatch":
        centros, fila["tiempo"] = miniBatch(X, k, semilla=semilla)
    elif metodo.startswith("prone"):
        variante = {"prone_varianza": "varianza", "prone_covarianza": "covarianza"}.get(metodo, "estandar")
        r = prone(X, k, semilla, variante)
        fila["tiempoSiembra"] = r["tiempoSinCentros"]
        centros = r["centros"]
        asignacionPropia = (r["centros"], r["asignacion"])
        if metodo == "prone_lloyd":
            densos = centros.toarray() if sp.issparse(centros) else centros
            centros, iteraciones, tiempoLloyd = lloyd(X, densos, maxIterLloyd, semilla=semilla)
            fila["tiempo"] = r["tiempoTotal"] + tiempoLloyd
            fila["iteraciones"] = iteraciones
        else:
            fila["tiempo"] = r["tiempoTotal"]
    else:
        raise ValueError(metodo)
    return centros, fila, asignacionPropia


def medirMemoria(metodo, X, k, semilla, maxIterLloyd):
    with MedidorMemoria() as medidor:
        ejecutar(metodo, X, k, semilla, maxIterLloyd)
    return medidor.megabytes


def correr(metodo, X, k, semilla, etiquetas, maxIterLloyd, conMemoria):
    centros, fila, asignacionPropia = ejecutar(metodo, X, k, semilla, maxIterLloyd)
    if conMemoria:
        fila["memoriaMB"] = medirMemoria(metodo, X, k, semilla, maxIterLloyd)
    if asignacionPropia is not None:
        fila["costoAsignacionPropia"] = costoConAsignacion(X, *asignacionPropia)
    fila.update(evaluar(X, centros, etiquetas))
    return fila


def asegurarEncabezado(ruta):
    if not ruta.exists():
        return
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    if filas and list(filas[0].keys()) == CAMPOS:
        return
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows({c: fila.get(c) or "" for c in CAMPOS} for fila in filas)


def hechas(ruta):
    if not ruta.exists():
        return set()
    with open(ruta, newline="", encoding="utf-8") as f:
        return {(r["dataset"], r["n"], r["k"], r["metodo"], r["semilla"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--n", type=int, default=0, help="submuestra de filas (0 = todas)")
    ap.add_argument("--ks", type=int, nargs="+", required=True)
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--metodos", nargs="+", default=["kpp", "prone"], choices=METODOS)
    ap.add_argument("--maxIterLloyd", type=int, default=50)
    ap.add_argument("--sinMemoria", action="store_true", help="no mide la memoria (por defecto se mide con la primera semilla)")
    ap.add_argument("--salida", default="resultados/experimentos.csv")
    a = ap.parse_args()

    X, etiquetas = datos.cargar(a.dataset.replace("_crudo", ""))
    if a.dataset.startswith("song") and "_crudo" not in a.dataset:
        X = datos.estandarizar(X)
    if a.n and a.n < X.shape[0]:
        filas = np.random.default_rng(12345).choice(X.shape[0], a.n, replace=False)
        X = X[np.sort(filas)]
        etiquetas = None if etiquetas is None else etiquetas[np.sort(filas)]
    n = X.shape[0]
    if any(m.startswith("prone") for m in a.metodos):
        prone(X[: min(n, 2000)], 2, 0)

    ruta = Path(a.salida)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    asegurarEncabezado(ruta)
    hecho = hechas(ruta)
    nuevo = not ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if nuevo:
            w.writeheader()
        for k in a.ks:
            for metodo in a.metodos:
                for semilla in a.semillas:
                    if (a.dataset, str(n), str(k), metodo, str(semilla)) in hecho:
                        continue
                    fila = correr(metodo, X, k, semilla, etiquetas, a.maxIterLloyd,
                                  not a.sinMemoria and semilla == a.semillas[0])
                    fila.update(dataset=a.dataset, n=n, k=k, metodo=metodo, semilla=semilla, maquina=platform.node())
                    w.writerow({c: fila.get(c, "") for c in CAMPOS})
                    f.flush()
                    print(f"{a.dataset} n={n} k={k} {metodo} s={semilla} "
                          f"t={fila['tiempo']:.3f}s costo={fila['costo']:.4g}", flush=True)


if __name__ == "__main__":
    main()
