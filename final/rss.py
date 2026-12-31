"""Un intérprete por medición. Misma matriz y calentamiento para cada método."""
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def hijo(metodo):
    from avance import medir_rss, ejecutar, datos, prone, threadpool_limits
    with threadpool_limits(limits=1):
        X,_ = datos.cargar('rcv1')
        prone(X[:2000],2,0)
        pico, aumento = medir_rss(lambda: ejecutar(metodo,X,4,0,20))
        print(metodo,pico,aumento)


if __name__ == '__main__':
    if len(sys.argv)>1:
        hijo(sys.argv[1])
    else:
        with (ROOT/'final/datos/rss.csv').open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['metodo','picoMiB','aumentoMiB'])
            for m in ['kpp','prone','kpp_lloyd','prone_lloyd','minibatch']:
                writer.writerow(subprocess.check_output([sys.executable,__file__,m],text=True).split())
                f.flush()
