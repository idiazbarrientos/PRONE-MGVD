import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics import pairwise_distances_argmin_min

from referencias import normasCuadradas


def costoConAsignacion(X, centros, asignacion):
    n = X.shape[0]
    normas = normasCuadradas(X)
    if sp.issparse(centros):
        normasCentros = np.asarray(centros.multiply(centros).sum(axis=1)).ravel()
    else:
        normasCentros = np.einsum("ij,ij->i", centros, centros)
    if sp.issparse(X):
        # Expandir centros[asignacion] puede crear n*d entradas y desbordar
        # índices int32. Agrupar sumas usa k*d como máximo y conserva el SSE.
        k = centros.shape[0]
        pertenencia = sp.csr_matrix(
            (np.ones(n), (asignacion, np.arange(n))), shape=(k, n)
        )
        sumas = pertenencia @ X
        cuentas = np.bincount(asignacion, minlength=k)
        cruzado = float(sumas.multiply(centros).sum(dtype=np.float64))
        costo = float(normas.sum(dtype=np.float64)) - 2.0 * cruzado + float(cuentas @ normasCentros)
        return max(costo, 0.0)
    total = 0.0
    paso = 200000
    for inicio in range(0, n, paso):
        fin = min(inicio + paso, n)
        bloque = X[inicio:fin]
        asig = asignacion[inicio:fin]
        cruzado = np.asarray(bloque.multiply(centros[asig]).sum(axis=1)).ravel() if sp.issparse(bloque) \
            else np.einsum("ij,ij->i", bloque, centros[asig])
        total += float(np.maximum(normas[inicio:fin] - 2.0 * cruzado + normasCentros[asig], 0.0).sum())
    return total


def asignarMasCercano(X, centros):
    indices, distancias = pairwise_distances_argmin_min(
        X, centros, metric="euclidean", metric_kwargs={"squared": True}
    )
    return indices, float(distancias.sum())


def costoMasCercano(X, centros):
    return asignarMasCercano(X, centros)[1]


def calidadContraEtiquetas(etiquetas, asignacion):
    return {
        "nmi": float(normalized_mutual_info_score(etiquetas, asignacion)),
        "ari": float(adjusted_rand_score(etiquetas, asignacion)),
    }
