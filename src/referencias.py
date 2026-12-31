import time

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans, MiniBatchKMeans


def normasCuadradas(X):
    if sp.issparse(X):
        return np.asarray(X.multiply(X).sum(axis=1)).ravel()
    return np.einsum("ij,ij->i", X, X)


def kmeansPlusPlus(X, k, semilla=0, normas=None):
    rng = np.random.default_rng(semilla)
    n = X.shape[0]
    if normas is None:
        normas = normasCuadradas(X)
    indices = np.empty(k, dtype=np.int64)
    indices[0] = rng.integers(n)
    p = np.full(n, np.inf)
    for t in range(k):
        if t > 0:
            acumulada = np.cumsum(p)
            total = acumulada[-1]
            if total <= 0:
                indices[t] = rng.integers(n)
            else:
                indices[t] = min(np.searchsorted(acumulada, rng.random() * total, side="right"), n - 1)
        fila = X[indices[t]]
        c = fila.toarray().ravel() if sp.issparse(fila) else fila
        productos = np.asarray(X @ c).ravel()
        distancias = normas - 2.0 * productos + normas[indices[t]]
        np.maximum(distancias, 0.0, out=distancias)
        np.minimum(p, distancias, out=p)
    centros = X[indices]
    return centros.toarray() if sp.issparse(centros) else np.array(centros)


def kmeansPlusPlusConTiempo(X, k, semilla=0):
    t0 = time.perf_counter()
    centros = kmeansPlusPlus(X, k, semilla)
    return centros, time.perf_counter() - t0


def lloyd(X, centrosIniciales, maxIter=100, tol=1e-4, semilla=0):
    t0 = time.perf_counter()
    modelo = KMeans(
        n_clusters=centrosIniciales.shape[0],
        init=centrosIniciales,
        n_init=1,
        max_iter=maxIter,
        tol=tol,
        algorithm="lloyd",
        random_state=semilla,
    )
    modelo.fit(X)
    return modelo.cluster_centers_, modelo.n_iter_, time.perf_counter() - t0


def miniBatch(X, k, tamanoLote=1024, semilla=0):
    t0 = time.perf_counter()
    modelo = MiniBatchKMeans(
        n_clusters=k,
        init="k-means++",
        batch_size=tamanoLote,
        n_init=1,
        random_state=semilla,
    )
    modelo.fit(X)
    return modelo.cluster_centers_, time.perf_counter() - t0
