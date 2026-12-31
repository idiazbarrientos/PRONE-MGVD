import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import datos
from metricas import asignarMasCercano, calidadContraEtiquetas, costoConAsignacion
from prone import direccionProyeccion, prone
from referencias import kmeansPlusPlus, lloyd


def costoFuerzaBruta(X, centros, asignacion=None):
    distancias = ((X[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2)
    if asignacion is None:
        return distancias.min(axis=1).sum()
    return distancias[np.arange(X.shape[0]), asignacion].sum()


def test_kmeansPlusPlusEligePuntosDistintosDelDataset():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6))
    centros = kmeansPlusPlus(X, 25, 3)
    assert centros.shape == (25, 6)
    assert len({tuple(c) for c in centros}) == 25
    filas = {tuple(x) for x in X}
    assert all(tuple(c) in filas for c in centros)


def test_kmeansPlusPlusDispersoIgualaDenso():
    rng = np.random.default_rng(1)
    Xd = rng.random((300, 30)) * (rng.random((300, 30)) < 0.3)
    assert np.allclose(kmeansPlusPlus(Xd, 10, 7), kmeansPlusPlus(sp.csr_matrix(Xd), 10, 7))


def test_costosCoincidenConFuerzaBruta():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 4))
    centros = rng.normal(size=(7, 4))
    asignacion = rng.integers(0, 7, size=500)
    assert np.isclose(costoConAsignacion(X, centros, asignacion), costoFuerzaBruta(X, centros, asignacion))
    indices, costo = asignarMasCercano(X, centros)
    assert np.isclose(costo, costoFuerzaBruta(X, centros))
    assert np.isclose(costoConAsignacion(X, centros, indices), costo)


def test_lloydNoEmpeoraLaSiembra():
    rng = np.random.default_rng(3)
    X = np.vstack([c + rng.normal(size=(200, 2)) for c in ([0, 0], [8, 0], [0, 8])])
    inicial = kmeansPlusPlus(X, 3, 0)
    centros, iteraciones, _ = lloyd(X, inicial)
    assert iteraciones >= 1
    assert asignarMasCercano(X, centros)[1] <= asignarMasCercano(X, inicial)[1] + 1e-9


@pytest.mark.parametrize("variante", ["estandar", "varianza", "covarianza"])
def test_variantesDeProyeccion(variante):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1000, 5)) * np.array([10.0, 1.0, 1.0, 0.1, 0.0])
    r = prone(X, 15, 2, variante)
    assert r["centros"].shape[1] == 5
    assert r["asignacion"].max() < r["centros"].shape[0]
    assert np.isfinite(costoConAsignacion(X, r["centros"], r["asignacion"]))


def test_varianzaIgnoraAtributosConstantes():
    X = np.column_stack([np.random.default_rng(5).normal(size=200), np.full(200, 3.0)])
    direccion = direccionProyeccion(X, "varianza", np.random.default_rng(0))
    assert direccion[1] == 0.0


def test_covarianzaRechazaDisperso():
    with pytest.raises(ValueError):
        prone(sp.csr_matrix(np.eye(10)), 3, 0, "covarianza")


def test_calidadContraEtiquetasPerfecta():
    etiquetas = np.repeat(np.arange(3), 10)
    r = calidadContraEtiquetas(etiquetas, (etiquetas + 1) % 3)
    assert np.isclose(r["nmi"], 1.0) and np.isclose(r["ari"], 1.0)


@pytest.mark.parametrize("nombre", ["song", "census", "rcv1"])
def test_datosDePruebaSeCargan(nombre):
    if not datos.rutaPrueba(nombre).exists():
        pytest.skip("datos de prueba no generados")
    X, y = datos.cargar(f"{nombre}_prueba")
    assert X.shape[0] == datos.FILAS_PRUEBA[nombre]
    assert (y is not None) == (nombre == "rcv1")


def test_medidorMemoriaDetectaUnaReserva():
    from memoria import MedidorMemoria
    with MedidorMemoria() as m:
        bloque = np.ones(50 * 2 ** 20 // 8)
        del bloque
    assert 40 < m.megabytes < 200
