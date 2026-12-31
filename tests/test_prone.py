import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prone import prone, siembra1D
from metricas import costoConAsignacion, costoMasCercano


def test_siembraAsignaAlCentroMasCercano():
    rng = np.random.default_rng(1)
    xs = np.sort(rng.normal(size=5000))
    for k in (1, 7, 100, 1000):
        posiciones, asignacion = siembra1D(xs, k, 3)
        centros = xs[posiciones]
        esperado = np.abs(xs[:, None] - centros[None, :]).min(axis=1)
        obtenido = np.abs(xs - centros[asignacion])
        assert np.allclose(esperado, obtenido)


def test_siembraConDuplicados():
    xs = np.sort(np.repeat(np.arange(5.0), 20))
    posiciones, asignacion = siembra1D(xs, 10, 0)
    assert asignacion.min() >= 0 and asignacion.max() < 10


def test_proneRecuperaGruposSeparados():
    rng = np.random.default_rng(0)
    centrosReales = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 50.0]])
    X = np.vstack([c + rng.normal(size=(500, 3)) for c in centrosReales])
    etiquetas = np.repeat(np.arange(4), 500)
    mejor = min(costoMasCercano(X, prone(X, 4, s)["centros"]) for s in range(10))
    assert mejor < 1.2 * 2000 * 3


def test_proneDispersoIgualaDenso():
    rng = np.random.default_rng(2)
    Xd = rng.random((300, 40)) * (rng.random((300, 40)) < 0.2)
    Xs = sp.csr_matrix(Xd)
    a = prone(Xd, 12, 5)
    b = prone(Xs, 12, 5)
    assert np.array_equal(a["asignacion"], b["asignacion"])
    assert np.allclose(a["centros"], b["centros"].toarray())


def test_costoConAsignacionMayorOIgualQueMasCercano():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2000, 10))
    r = prone(X, 20, 1)
    assert costoConAsignacion(X, r["centros"], r["asignacion"]) >= costoMasCercano(X, r["centros"]) - 1e-6
