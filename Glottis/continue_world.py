"""Continue original high-pressure state without modifying the input checkpoint."""
from pathlib import Path
import json,time,sys,shutil
from engine import World,T,asdict
from listener import Listener,FIELDS,DT
root=Path(__file__).resolve().parent
src=root.parent/'Language'/'observed'/'state.pt'
if shutil.disk_usage(root).free<35*1024**3:raise RuntimeError('Check storage budget')
w=World.load(src)
assert w.t==24000 and int(w.alive.sum())==1986 and w.c.pressure_level==1
out=root/'observed';out.mkdir()
rec=Listener(out/'streams',every=16,chunk=100)
(out/'settings.json').write_text(json.dumps(dict(config=asdict(w.c),schema=DT.descr,ctx=DT.names,first=w.t,
    last_exclusive=50000,every=16,from_checkpoint='Language/observed/state.pt'),indent=2))
start=time.perf_counter()
print('loaded',w.t,w.seq,w.births,w.deaths,flush=True)
while w.t<50000:
    rec.step(w)
    if w.events:
        with (out/'events.jsonl').open('a') as f:f.writelines(json.dumps(e)+'\n' for e in w.events)
        w.events.clear()
    if w.t%100==0:
        live=w.i[w.alive]
        v=dict(t=w.t,n=len(live),births=w.births,deaths=w.deaths,gen=int(w.gen[live].max()) if len(live) else 0,
            plant=float(w.plant.mean()),moist=float(w.moist.mean()),seconds=round(time.perf_counter()-start,1))
        print(json.dumps(v),flush=True)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
        if not len(live) or shutil.disk_usage(root).free<10*1024**3:break
rec.flush()
w.save(out/'state.pt')
print('finished',w.t,time.perf_counter()-start,flush=True)

