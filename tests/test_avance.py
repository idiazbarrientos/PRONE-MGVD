"""Regresiones necesarias para preparar y explicar el avance."""
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import datos
from metricas import costoConAsignacion
from prone import siembra1D,centrosPorGrupo


def test_generar_prueba_conserva_csr_y_etiquetas(tmp_path,monkeypatch):
    X=sp.csr_matrix(np.arange(60,dtype=np.float32).reshape(12,5))
    y=np.arange(12)%4
    monkeypatch.setattr(datos,'CARPETA',tmp_path/'cache')
    monkeypatch.setattr(datos,'CARPETA_PRUEBA',tmp_path/'prueba')
    monkeypatch.setattr(datos,'cargar',lambda nombre:(X,y))
    datos.generarPrueba('rcv1',7)
    obtenido,etiquetas=datos.cargarPrueba('rcv1')
    indices=np.sort(np.random.default_rng(datos.SEMILLA_PRUEBA).choice(12,7,replace=False))
    assert sp.isspmatrix_csr(obtenido)
    np.testing.assert_array_equal(obtenido.toarray(),X[indices].toarray())
    np.testing.assert_array_equal(etiquetas,y[indices])


def test_ejemplo_del_avance_centros_y_costo_original():
    X=np.array([[0.,0.],[0.,2.],[6.,0.],[6.,2.]])
    v=np.array([1.,.5])
    np.testing.assert_array_equal(X@v,[0.,1.,6.,7.])
    sigma=np.array([0,0,1,1])
    centros,_=centrosPorGrupo(X,sigma,2)
    np.testing.assert_array_equal(centros,[[0.,1.],[6.,1.]])
    assert costoConAsignacion(X,centros,sigma)==4.


def test_costo_disperso_no_expande_un_centro_por_fila():
    class CentrosSinExpansion(sp.csr_matrix):
        def __getitem__(self,key):
            if isinstance(key,np.ndarray) and key.size>self.shape[0]:
                raise AssertionError('No repetir los centros por cada fila')
            return super().__getitem__(key)
    rng=np.random.default_rng(82)
    X=rng.normal(size=(80,11));X[rng.random(X.shape)<.7]=0
    C=rng.normal(size=(3,11));sigma=rng.integers(0,3,size=80)
    esperado=((X-C[sigma])**2).sum()
    assert np.isclose(costoConAsignacion(sp.csr_matrix(X),CentrosSinExpansion(C),sigma),esperado)
    assert np.isclose(costoConAsignacion(sp.csr_matrix(X),C,sigma),esperado)


def test_centros_dispersos_conservan_float32_como_la_ruta_densa():
    rng=np.random.default_rng(5)
    X=rng.random((40,7)).astype(np.float32)
    sigma=np.arange(40)%3
    denso,_=centrosPorGrupo(X,sigma,3)
    disperso,_=centrosPorGrupo(sp.csr_matrix(X),sigma,3)
    assert disperso.dtype==denso.dtype==np.float32
    np.testing.assert_allclose(denso,disperso.toarray(),rtol=1e-6)
