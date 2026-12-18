"""Fresh high-pressure experiment, 24000 steps."""
from pathlib import Path
import json,time,sys,shutil
from engine import World,T,asdict
from listener import Listener,FIELDS,DT
root=Path(__file__).resolve().parent
from engine import Config
import numpy as np
assert shutil.disk_usage(root).free>35*1024**3
w=World(Config(**json.loads((root/'stress.json').read_text())))
assert w.t==0 and w.seq==10000 and not w.hidden.any() and not w.age.any()
out=root/'fresh';out.mkdir()
np.savez(out/'initial.npz',gene=w.gate_gene.cpu().numpy(),pos=w.pos.cpu().numpy(),body=w.body.cpu().numpy(),water=w.water.cpu().numpy())
rec=Listener(out/'streams',every=32,chunk=100)
(out/'settings.json').write_text(json.dumps(dict(config=asdict(w.c),schema=DT.descr,ctx=DT.names,first=w.t,
    last_exclusive=24000,every=32,from_checkpoint=None),indent=2))
start=time.perf_counter()
print('fresh',w.t,w.seq,w.births,w.deaths,flush=True)
while w.t<24000:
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


