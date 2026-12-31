"""Comprueba la interpretación de las métricas y la integridad de la entrega."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import silhouette_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final'))
from alternativas import medir
from resumen import calcular, reunir, leer, datos, metodos


def test_numeros_de_grupo_son_arbitrarios():
    X=np.array([[0.],[0.2],[4.],[4.2],[8.],[8.2]])
    y=np.array([0,0,1,1,2,2])
    z=np.array([9,9,2,2,5,5])
    n,pureza,exactitud,sil,nmi,ari,ami=medir(X,y,z)
    assert n==6
    np.testing.assert_allclose([pureza,exactitud,nmi,ari,ami],1.)
    assert sil==pytest.approx(silhouette_score(X,y))


def test_pureza_y_exactitud_reaccionan_distinto_a_fragmentacion():
    X=np.arange(8).reshape(-1,1)
    y=np.repeat([0,1],4)
    z=np.repeat([0,1,2,3],2)
    _,pureza,exactitud,_,nmi,ari,_=medir(X,y,z)
    assert pureza==1 and exactitud==.5
    assert 0<ari<nmi<1


def test_controles_son_completos():
    filas=leer(datos/'controles.csv')
    assert len(filas)==len({(z['serie'],z['metodo'],z['limite'],z['semilla']) for z in filas})==80
    assert all(int(z['iteraciones'])<300 for z in filas if z['limite']=='300')
    assert {z['metodo'] for z in leer(datos/'rss.csv')}==set(metodos)
    assert {z['n'] for z in leer(datos/'alternativas.csv')}=={'4269'}


def test_configuraciones_y_resultados_publicados():
    grupos=reunir()
    tabla=calcular(grupos)
    assert sum(obj.rep for obj in tabla.values())==200
    for (dataset,k,m),rows in grupos.items():
        for row in rows:
            assert float(row['tiempoTotalConEvaluacion'])==pytest.approx(
                float(row['tiempoAlgoritmo'])+float(row['tiempoEvaluacion']))
            assert 0<float(row['costoCercano'])
            if dataset.startswith('n') or dataset=='rcv1':
                assert 0<=float(row['nmiCercano'])<=1
                assert -1<=float(row['ariCercano'])<=1
            if m=='prone_lloyd':
                assert float(row['costoCercano'])<=float(row['costoPropio'])*1.00001
                assert tabla[dataset,k,m].p is None
    assert tabla['rcv1',4,'prone_lloyd'].ari>tabla['rcv1',4,'prone'].ari


def test_barrido_complementario_y_reinicios():
    rows = leer(datos/'complemento.csv')
    assert len(rows) == len({(r['serie'],r['n'],r['k'],r['semilla'],r['metodo']) for r in rows}) == 280
    assert all(int(r['centros']) == int(r['k']) for r in rows)
    for nombre in ['song_prueba','census_prueba']:
        for metodo in ('prone','kpp'):
            assert {int(r['k']) for r in rows if r['serie']==nombre and r['metodo']==metodo} == {
                10,25,50,100,250,500,1000,2500,5000}
    for semilla in range(5):
        x = {r['metodo']:float(r['sse']) for r in rows
             if r['serie']=='rcv1' and int(r['semilla'])==semilla}
        assert x['prone_4'] <= x['prone_2'] <= x['prone_1']
