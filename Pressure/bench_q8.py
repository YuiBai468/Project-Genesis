"""Paired throughput measurements on P40. No GUI, sampling or file IO inside timed loop."""
from engine import World,Config,T
import time,gc,json,statistics
def run(backend):
    gc.collect();T.cuda.empty_cache();T.cuda.reset_peak_memory_stats()
    w=World(Config(n=10000,capacity=12000,side=384,backend=backend))
    for i in range(5):w.step()
    T.cuda.synchronize()
    def measure(fn,n):
        T.cuda.synchronize()
        t=time.perf_counter()
        for _ in range(n):fn()
        T.cuda.synchronize()
        return time.perf_counter()-t
    early=40/measure(w.step,40)
    series=[32/measure(w.step,32) for _ in range(3)]
    before=int(w.alive.sum())
    neural=measure(w.think,50)*20
    print(json.dumps(dict(backend=backend,early=early,steady=series,median=statistics.median(series),
        population=before,think_ms=neural,peak_MiB=T.cuda.max_memory_allocated()/2**20,
        allocated_MiB=T.cuda.memory_allocated()/2**20,finite=bool(w.head.isfinite().all()))),flush=True)
if __name__=='__main__':
    print(T.cuda.get_device_name(),T.__version__,flush=True)
    for b in ('torch','fast','q8'):run(b)
