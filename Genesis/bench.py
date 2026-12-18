import torch as T, time, json, gc, platform
from engine import World, Config, P
print(platform.platform(),platform.python_version(),T.__version__,T.cuda.get_device_name(0),P,flush=True)
for n,s,mode in [(128,64,'hybrid'),(1024,128,'hybrid'),(10000,384,'hybrid'),(10000,384,'evo')]:
    gc.collect()
    T.cuda.empty_cache()
    T.cuda.reset_peak_memory_stats()
    w=World(Config(n=n,capacity=int(n*1.2),side=s,mode=mode))
    for _ in range(5):w.step()
    T.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(40):w.step()
    T.cuda.synchronize()
    elapsed=time.perf_counter()-start
    print(json.dumps(dict(n=n,capacity=w.n,side=s,mode=mode,steps=40,seconds=elapsed,
        steps_s=40/elapsed,peak_MiB=T.cuda.max_memory_allocated()/2**20,
        reserved_MiB=T.cuda.max_memory_reserved()/2**20,births=w.births,deaths=w.deaths,
        delta=float((w.head.flatten(1)-w.genome[:,-5635:]).abs().mean()))),flush=True)
    del w
