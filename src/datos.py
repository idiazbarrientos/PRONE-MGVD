import argparse
import hashlib
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

RAIZ = Path(__file__).resolve().parents[1]
CARPETA = RAIZ / "datos"
CARPETA_COMPARTIDA = RAIZ / "datos_compartidos"
CARPETA_PRUEBA = RAIZ / "datos_prueba"
FUENTES = {
    "song": ("https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip",
             "06f801af323bb7798e800583acce4ea1ed2697ac12c23f4424aea0a7a3d09e11"),
    "census": ("https://archive.ics.uci.edu/static/public/116/us+census+data+1990.zip",
               "a9a1b84168456ab65b0f2fba7df2c1025aac15b61cd9667c6459f83dcf30b61a"),
}
DATASETS = ["song", "census", "rcv1"]
RAICES_RCV1 = ["CCAT", "ECAT", "GCAT", "MCAT"]
FILAS_PRUEBA = {"song": 10000, "census": 10000, "rcv1": 5000}
SEMILLA_PRUEBA = 2026
REINTENTOS = 8
BLOQUE = 1 << 20


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for parte in iter(lambda: f.read(BLOQUE), b""):
            h.update(parte)
    return h.hexdigest()


def descargar(url, destino, esperado=None):
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists():
        return destino
    parcial = destino.with_name(destino.name + ".parcial")
    for intento in range(1, REINTENTOS + 1):
        try:
            hecho = parcial.stat().st_size if parcial.exists() else 0
            pedido = urllib.request.Request(url, headers={"Range": f"bytes={hecho}-"} if hecho else {})
            with urllib.request.urlopen(pedido, timeout=60) as r:
                if hecho and r.status != 206:
                    hecho = 0
                total = hecho + int(r.headers.get("Content-Length", 0))
                with open(parcial, "ab" if hecho else "wb") as f:
                    avisado = 0
                    while parte := r.read(BLOQUE):
                        f.write(parte)
                        hecho += len(parte)
                        if total and hecho * 10 // total > avisado:
                            avisado = hecho * 10 // total
                            print(f"  {destino.name}: {hecho / 1e6:.0f} de {total / 1e6:.0f} MB", flush=True)
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            print(f"  intento {intento} de {REINTENTOS} fallido ({e}); reintentando", flush=True)
            time.sleep(min(60, 5 * intento))
    else:
        raise RuntimeError(f"no se pudo descargar {url}; volver a ejecutar para continuar donde quedo")
    if esperado and sha256(parcial) != esperado:
        parcial.unlink()
        raise RuntimeError(f"{destino.name}: el checksum no coincide; se borro la descarga, volver a ejecutar")
    parcial.rename(destino)
    return destino


def leerZip(nombre, filtro, filasSaltadas=0):
    url, esperado = FUENTES[nombre]
    zipa = descargar(url, CARPETA / f"{nombre}.zip", esperado)
    print(f"  procesando {zipa.name}", flush=True)
    with zipfile.ZipFile(zipa) as z:
        interno = [n for n in z.namelist() if filtro(n.lower())][0]
        with z.open(interno) as f:
            return np.loadtxt(f, delimiter=",", dtype=np.float32, skiprows=filasSaltadas)


def cargarSong():
    cache = CARPETA / "song.npy"
    if cache.exists():
        return np.load(cache)
    datos = leerZip("song", lambda n: n.endswith(".txt"))
    X = np.ascontiguousarray(datos[:, 1:])
    np.save(cache, X)
    return X


def cargarCensus():
    cache = CARPETA / "census.npy"
    compartido = CARPETA_COMPARTIDA / "census.npz"
    if cache.exists():
        return np.load(cache)
    CARPETA.mkdir(parents=True, exist_ok=True)
    if compartido.exists():
        with np.load(compartido) as z:
            X = z["X"].astype(np.float32)
    else:
        datos = leerZip("census", lambda n: n.endswith(".txt") and "data" in n, filasSaltadas=1)
        X = np.ascontiguousarray(datos[:, 1:])
        guardarCompartido(X)
    np.save(cache, X)
    return X


def guardarCompartido(X):
    if X.min() < 0 or X.max() > 255 or not np.all(X == np.round(X)):
        raise ValueError("Census no cabe en uint8: revisar el archivo de origen")
    CARPETA_COMPARTIDA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CARPETA_COMPARTIDA / "census.npz", X=X.astype(np.uint8))


def cargarRcv1():
    cache = CARPETA / "rcv1_X.npz"
    cacheEtiquetas = CARPETA / "rcv1_y.npy"
    if cache.exists() and cacheEtiquetas.exists():
        return sp.load_npz(cache), np.load(cacheEtiquetas)
    from sklearn.datasets import fetch_rcv1
    print("  descargando RCV1 con scikit-learn (~650 MB; si se corta, volver a ejecutar)", flush=True)
    rcv1 = fetch_rcv1(data_home=str(CARPETA / "sklearn"), n_retries=REINTENTOS, delay=10.0)
    X = rcv1.data.astype(np.float32).tocsr()
    nombres = list(rcv1.target_names)
    columnas = [nombres.index(r) for r in RAICES_RCV1]
    Y = rcv1.target.tocsc()[:, columnas].toarray()
    unica = Y.sum(axis=1) == 1
    etiquetas = np.full(X.shape[0], -1, dtype=np.int64)
    etiquetas[unica] = Y[unica].argmax(axis=1)
    sp.save_npz(cache, X)
    np.save(cacheEtiquetas, etiquetas)
    return X, etiquetas


def estandarizar(X):
    media = X.mean(axis=0)
    desviacion = X.std(axis=0)
    desviacion[desviacion == 0] = 1.0
    return ((X - media) / desviacion).astype(np.float32)


def rutaPrueba(nombre):
    return CARPETA_PRUEBA / f"{nombre}.npz"


def generarPrueba(nombre, filas):
    cache = CARPETA / f"{nombre}.npy"
    X, y = (np.load(cache, mmap_mode="r"), None) if cache.exists() else cargar(nombre)
    elegidas = np.sort(np.random.default_rng(SEMILLA_PRUEBA).choice(X.shape[0], filas, replace=False))
    submuestra = X[elegidas]
    X = submuestra.tocsr() if sp.issparse(submuestra) else np.array(submuestra)
    y = np.full(filas, -1, dtype=np.int64) if y is None else y[elegidas]
    CARPETA_PRUEBA.mkdir(parents=True, exist_ok=True)
    if sp.issparse(X):
        X = X.tocsr()
        np.savez_compressed(rutaPrueba(nombre), data=X.data, indices=X.indices, indptr=X.indptr,
                            shape=np.array(X.shape), etiquetas=y)
    else:
        np.savez_compressed(rutaPrueba(nombre), X=X, etiquetas=y)
    return rutaPrueba(nombre)


def cargarPrueba(nombre):
    with np.load(rutaPrueba(nombre)) as z:
        if "X" in z:
            X = z["X"]
        else:
            X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        y = z["etiquetas"]
    return X, (y if (y >= 0).any() else None)


def cargar(nombre):
    if nombre.endswith("_prueba"):
        return cargarPrueba(nombre[: -len("_prueba")])
    if nombre == "song":
        return cargarSong(), None
    if nombre == "census":
        return cargarCensus(), None
    if nombre == "rcv1":
        return cargarRcv1()
    raise ValueError(f"dataset desconocido: {nombre}")


def listo(nombre):
    if nombre == "rcv1":
        return (CARPETA / "rcv1_X.npz").exists() and (CARPETA / "rcv1_y.npy").exists()
    return (CARPETA / f"{nombre}.npy").exists()


def estado():
    for nombre in DATASETS:
        if listo(nombre):
            texto = "listo en datos/"
        elif nombre == "census" and (CARPETA_COMPARTIDA / "census.npz").exists():
            texto = "en datos_compartidos/ (se prepara sin internet en segundos)"
        else:
            texto = "falta descargar"
        prueba = "si" if rutaPrueba(nombre).exists() else "no"
        print(f"{nombre:7s} {texto}; datos de prueba: {prueba}")


def main():
    ap = argparse.ArgumentParser(description="Descarga y prepara los datasets del proyecto")
    sub = ap.add_subparsers(dest="accion", required=True)
    sub.add_parser("estado", help="muestra que datasets estan listos en este PC")
    d = sub.add_parser("descargar", help="descarga y procesa lo que falte, y genera los datos de prueba que falten")
    d.add_argument("datasets", nargs="*", choices=DATASETS, default=DATASETS)
    p = sub.add_parser("prueba", help="regenera los datos de prueba desde los datos completos")
    p.add_argument("datasets", nargs="*", choices=DATASETS, default=DATASETS)
    m = sub.add_parser("mostrar", help="carga los datasets y muestra su tamano")
    m.add_argument("datasets", nargs="*", default=DATASETS)
    a = ap.parse_args()

    if a.accion == "estado":
        estado()
    elif a.accion == "descargar":
        for nombre in a.datasets:
            if listo(nombre):
                print(f"{nombre}: ya estaba listo")
            else:
                print(f"{nombre}: preparando", flush=True)
                inicio = time.time()
                X, _ = cargar(nombre)
                print(f"{nombre}: listo, {X.shape[0]} x {X.shape[1]} ({time.time() - inicio:.0f} s)", flush=True)
                del X
            if not rutaPrueba(nombre).exists():
                print(f"{nombre}: datos de prueba en {generarPrueba(nombre, FILAS_PRUEBA[nombre])}")
        estado()
    elif a.accion == "prueba":
        for nombre in a.datasets:
            ruta = generarPrueba(nombre, FILAS_PRUEBA[nombre])
            print(nombre, ruta, f"{ruta.stat().st_size / 1e6:.1f} MB")
    else:
        for nombre in a.datasets:
            X, y = cargar(nombre)
            print(nombre, X.shape, X.dtype, "" if y is None else f"etiquetas unicas: {(y >= 0).sum()}")


if __name__ == "__main__":
    main()
