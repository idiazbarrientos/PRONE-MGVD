"""Resume únicamente la serie complementaria. No mezcla tiempos del estudio principal."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
series = defaultdict(list)
with (base/'datos/complemento.csv').open() as file:
    for r in csv.DictReader(file):
        key = r['serie'], int(r['n']), int(r['k']), r['metodo']
        series[key].append(r)
assert len(series) == 56
resumen = {}
for key, filas in series.items():
    assert sorted(int(r['semilla']) for r in filas) == list(range(5))
    assert all(int(r['centros']) == key[2] for r in filas)
    row = dict(zip(['serie','n','k','metodo'], key))
    for campo in ['segundos','sse','propio','nmi','ari']:
        vals = [float(r[campo]) for r in filas if r[campo]]
        row[campo] = mean(vals) if vals else None
        row[campo+'_DE'] = stdev(vals) if vals else None
    resumen[key] = row
with (base/'resumen_extra.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(row))
    writer.writeheader()
    writer.writerows(resumen.values())

fig, axes = plt.subplots(1, 2, figsize=(11,4.5), layout='constrained')
for d, color in [('song_prueba','#155673'),('census_prueba','#ad4b20')]:
    ks = sorted({k for name,n,k,m in series if name==d})
    def cociente(k, variable):
        a = resumen[d,10000,k,'kpp'][variable]
        b = resumen[d,10000,k,'prone'][variable]
        return a/b if variable=='segundos' else b/a
    for ax,var in zip(axes,['segundos','sse']):
        ax.plot(ks,[cociente(k,var) for k in ks],marker='o',label=d.split('_')[0].title(),color=color)
for ax,title in zip(axes,['Tiempo de siembra de k-means++ / PRONE','SSE cercano de PRONE / k-means++']):
    ax.set(xscale='log',yscale='log',xlabel='Número de grupos (k)',title=title)
    ax.axhline(1,color='gray',linestyle='--',lw=1)
    ax.legend()
    ax.grid(alpha=.2)
fig.suptitle('Muestras de 10.000 filas por conjunto, cinco semillas por punto',weight='bold')
fig.savefig(base/'barrido.png',dpi=160)
