"""Tablas de la entrega. Una fila por semilla y una media por configuración."""
import csv
import statistics as st
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace

base = Path(__file__).resolve().parent
datos = base/'datos'
metodos = ['kpp','prone','kpp_lloyd','prone_lloyd','minibatch']
nombres = ['k-means++','PRONE','k-means++ + Lloyd','PRONE + Lloyd','Mini-batch']
campos = dict(t='tiempoAlgoritmo', total='tiempoTotalConEvaluacion', c='costoCercano',
              p='costoPropio', nmi='nmiCercano', ari='ariCercano', np='nmiPropio', ap='ariPropio')


def leer(ruta):
    with ruta.open() as f:
        return list(csv.DictReader(f))


def reunir():
    grupos = defaultdict(list)
    archivos = [datos/(x+'.csv') for x in ['rcv1','r_extra','census','c_extra','n10000','n100000','n400000','refinados','song_extra',
                   'n10000_extra','n100000_extra','n400000_extra']]
    archivos.append(base.parent/'resultados/avance/song_confirmado.csv')
    for ruta in archivos:
        for r in leer(ruta):
            d,k,m = r['dataset'],int(r['k']),r['metodo']
            if ruta.stem.startswith('n'):
                d = ruta.stem.split("_")[0]
            esperado={'rcv1':804414,'song':515345,'census':2458285}
            assert int(r['n'])==(int(d[1:]) if d.startswith('n') else esperado[d])
            if d=='rcv1':
                assert int(r['nEtiquetasValidas'])==685071
            assert int(r['centrosObtenidos']) == k
            if r['costoPropio']:
                assert float(r['costoCercano']) <= 1.00001*float(r['costoPropio'])
            grupos[d,k,m].append(r)
    return grupos


def calcular(grupos):
    tabla={}
    for (d,k,m),rows in grupos.items():
        rep = 5
        assert sorted(int(r['semilla']) for r in rows)==list(range(rep)),(d,k,m)
        a=dict(serie=d,k=k,metodo=m,rep=rep,n=int(rows[0]['n']),
               enLimite=sum(r['iteraciones']=='20' for r in rows))
        for sigla, campo in campos.items():
            # La etiqueta propia de PRONE + Lloyd es el estado previo al refinamiento.
            vals=[float(r[campo]) for r in rows if r[campo] and
                  not (m=='prone_lloyd' and sigla in ('np','ap','p'))]
            a[sigla]=st.mean(vals) if vals else None
            a[sigla+'SD']=st.stdev(vals) if vals else None
        tabla[d,k,m]=SimpleNamespace(**a)
    assert len(tabla)==40
    return tabla


def exportar(tabla):
    with (base/'resumen.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(vars(next(iter(tabla.values())))))
        w.writeheader()
        for key in sorted(tabla):
            w.writerow(vars(tabla[key]))


if __name__=='__main__':
    exportar(calcular(reunir()))
