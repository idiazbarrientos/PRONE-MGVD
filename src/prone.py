import time

import numpy as np
import scipy.sparse as sp
from numba import njit


def siembra1D(xs, k, semilla):
    n = xs.shape[0]
    tamano = 1
    while tamano < n:
        tamano *= 2
    arbol = np.zeros(2 * tamano)
    p = np.empty(n)
    asignacion = np.zeros(n, dtype=np.int64)
    posiciones = np.empty(k, dtype=np.int64)
    sembrar(xs, k, semilla, tamano, arbol, p, asignacion, posiciones)
    return posiciones, asignacion


@njit(cache=True)
def sembrar(xs, k, semilla, tamano, arbol, p, asignacion, posiciones):
    n = xs.shape[0]
    np.random.seed(semilla)

    primero = np.random.randint(0, n)
    posiciones[0] = primero
    for i in range(n):
        d = xs[i] - xs[primero]
        p[i] = d * d
        arbol[tamano + i] = p[i]
    for nodo in range(tamano - 1, 0, -1):
        arbol[nodo] = arbol[2 * nodo] + arbol[2 * nodo + 1]

    for t in range(1, k):
        total = arbol[1]
        if total <= 0.0:
            j = np.random.randint(0, n)
        else:
            r = np.random.random() * total
            nodo = 1
            while nodo < tamano:
                if r < arbol[2 * nodo]:
                    nodo = 2 * nodo
                else:
                    r -= arbol[2 * nodo]
                    nodo = 2 * nodo + 1
            j = nodo - tamano
            if j >= n:
                j = n - 1
        posiciones[t] = j

        izq = j
        i = j
        while i >= 0:
            d = xs[i] - xs[j]
            d *= d
            if d < p[i]:
                p[i] = d
                asignacion[i] = t
                izq = i
                i -= 1
            else:
                break
        der = j
        i = j + 1
        while i < n:
            d = xs[i] - xs[j]
            d *= d
            if d < p[i]:
                p[i] = d
                asignacion[i] = t
                der = i
                i += 1
            else:
                break

        if izq <= der:
            for i in range(izq, der + 1):
                arbol[tamano + i] = p[i]
            a = (tamano + izq) >> 1
            b = (tamano + der) >> 1
            while a >= 1:
                for nodo in range(a, b + 1):
                    arbol[nodo] = arbol[2 * nodo] + arbol[2 * nodo + 1]
                a >>= 1
                b >>= 1


def direccionProyeccion(X, variante, rng):
    d = X.shape[1]
    g = rng.standard_normal(d)
    if variante == "estandar":
        return g
    if variante == "varianza":
        if sp.issparse(X):
            media = np.asarray(X.mean(axis=0)).ravel()
            media2 = np.asarray(X.multiply(X).mean(axis=0)).ravel()
            varianza = np.maximum(media2 - media ** 2, 0.0)
        else:
            varianza = X.var(axis=0)
        return g * np.sqrt(varianza)
    if variante == "covarianza":
        if sp.issparse(X):
            raise ValueError("la variante covarianza requiere datos densos")
        covarianza = np.cov(X, rowvar=False)
        valores, vectores = np.linalg.eigh(covarianza)
        raiz = vectores * np.sqrt(np.maximum(valores, 0.0))
        return raiz @ g
    raise ValueError(f"variante desconocida: {variante}")


def sumarPorGrupo(X, asignacion, k):
    sumas = np.zeros((k, X.shape[1]))
    cuentas = np.zeros(k)
    acumular(X, asignacion, sumas, cuentas)
    return sumas, cuentas


@njit(cache=True)
def acumular(X, asignacion, sumas, cuentas):
    n, d = X.shape
    for i in range(n):
        g = asignacion[i]
        cuentas[g] += 1.0
        for j in range(d):
            sumas[g, j] += X[i, j]


def centrosPorGrupo(X, asignacion, k):
    n = X.shape[0]
    if not sp.issparse(X):
        sumas, cuentas = sumarPorGrupo(np.ascontiguousarray(X), asignacion, k)
        validos = cuentas > 0
        return (sumas[validos] / cuentas[validos, None]).astype(X.dtype), validos
    pertenencia = sp.csr_matrix(
        (np.ones(n), (asignacion, np.arange(n))), shape=(k, n)
    )
    cuentas = np.asarray(pertenencia.sum(axis=1)).ravel()
    sumas = pertenencia @ X
    vacios = cuentas == 0
    cuentas[vacios] = 1.0
    if sp.issparse(sumas):
        centros = sp.diags(1.0 / cuentas) @ sumas
    else:
        centros = np.asarray(sumas) / cuentas[:, None]
    return centros[~vacios].astype(X.dtype), ~vacios


def prone(X, k, semilla=0, variante="estandar"):
    rng = np.random.default_rng(semilla)
    t0 = time.perf_counter()
    direccion = direccionProyeccion(X, variante, rng)
    proyeccion = np.asarray(X @ direccion.astype(X.dtype, copy=False)).ravel().astype(np.float64)
    orden = np.argsort(proyeccion, kind="stable")
    ordenada = proyeccion[orden]
    t1 = time.perf_counter()
    posiciones, asigOrdenada = siembra1D(ordenada, k, int(semilla))
    t2 = time.perf_counter()
    asignacion = np.empty(X.shape[0], dtype=np.int64)
    asignacion[orden] = asigOrdenada
    centros, validos = centrosPorGrupo(X, asignacion, k)
    if not validos.all():
        nuevoId = np.cumsum(validos) - 1
        asignacion = nuevoId[asignacion]
    t3 = time.perf_counter()
    return {
        "centros": centros,
        "asignacion": asignacion,
        "tiempoProyeccion": t1 - t0,
        "tiempoSiembra": t2 - t1,
        "tiempoCentros": t3 - t2,
        "tiempoSinCentros": t2 - t0,
        "tiempoTotal": t3 - t0,
    }
