import gc
import tracemalloc

MB = 1 << 20


class MedidorMemoria:
    def __init__(self):
        self.megabytes = 0.0

    def __enter__(self):
        gc.collect()
        tracemalloc.start()
        tracemalloc.reset_peak()
        self.base = tracemalloc.get_traced_memory()[0]
        return self

    def __exit__(self, *_):
        self.megabytes = max(tracemalloc.get_traced_memory()[1] - self.base, 0) / MB
        tracemalloc.stop()
        return False
