"""Comparación ilustrativa con la misma muestra y la misma partición para cada métrica."""
from pathlib import Path
import sys
import csv
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (silhouette_score, normalized_mutual_info_score,
                             adjusted_rand_score, adjusted_mutual_info_score)
from sklearn.metrics.cluster import contingency_matrix
from threadpoolctl import threadpool_limits
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'src'))
import datos
from prone import prone
from metricas import asignarMasCercano


def medir(x, y, z):
    tabla = contingency_matrix(y,z)
    i,j = linear_sum_assignment(-tabla)
    return [len(y), tabla.max(axis=0).sum()/len(y), tabla[i,j].sum()/len(y),
            silhouette_score(x,z), normalized_mutual_info_score(y,z),
            adjusted_rand_score(y,z),adjusted_mutual_info_score(y,z)]


if __name__ == '__main__':
    with threadpool_limits(limits=1), (root/'final/datos/alternativas.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['k','asignacion','n','pureza','exactitud1a1','silueta','NMI','ARI','AMI'])
        X,Y = datos.cargarPrueba('rcv1')
        mask = Y>=0
        for k in (4,10,50):
            p = prone(X,k,0)
            z,_ = asignarMasCercano(X,p['centros'].toarray())
            for nombre, labels in [('propia',p['asignacion']),('cercana',z)]:
                w.writerow([k,nombre,*medir(X[mask],Y[mask],labels[mask])])
