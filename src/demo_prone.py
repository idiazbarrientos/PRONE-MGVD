"""Ejemplo pedagógico con dirección fija; no es un benchmark ni una garantía JL.

Desde MGVD: python src/demo_prone.py
Usa el mismo seeding 1D y cálculo de centros que la implementación de PRONE.
"""
import json
import numpy as np
from metricas import costoConAsignacion
from prone import siembra1D,centrosPorGrupo


def ejemplo():
    X=np.array([[0.,0.],[0.,2.],[6.,0.],[6.,2.]])
    v=np.array([1.,.5])
    y=X@v
    orden=np.argsort(y,kind='stable')
    posiciones,etiquetas=siembra1D(y[orden],2,0)
    sigma=np.empty(4,dtype=np.int64);sigma[orden]=etiquetas
    centros,_=centrosPorGrupo(X,sigma,2)
    return {'tipo':'Ejemplo didáctico, dirección fija en lugar de un sorteo gaussiano',
            'X':X.tolist(),'v':v.tolist(),'proyeccion':y.tolist(),
            'indicesCentrosEnOrden':posiciones.tolist(),'asignacion':sigma.tolist(),
            'centrosOriginales':centros.tolist(),'costoOriginal':costoConAsignacion(X,centros,sigma)}

if __name__=='__main__':print(json.dumps(ejemplo(),ensure_ascii=False,indent=2))
