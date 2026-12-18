"""Fresh randomized population, one run per treatment. Run from this directory."""
from engine import *
import json,sys,time,base64,hashlib
from pathlib import Path
import numpy as np
from observe import raster
root=Path(__file__).resolve().parent
branch='stress'
assert len(sys.argv)==1
out=root/branch
cfg=json.loads((root/(branch+'.json')).read_text(encoding='utf8'))
w=World(Config(**cfg))
assert w.t==0 and w.births==0 and not w.age.any() and not w.hidden.any()
out.mkdir()
start=time.perf_counter()
rng=np.random.default_rng(61541)
orig=w.uid.clone()
def log(key,v):
    with (out/(key+'.jsonl')).open('a') as f:f.write(json.dumps(v)+'\n')
log('settings',asdict(w.c))
z=w.zeros(w.n,11)
def sample(t):
    live=w.i[w.alive]
    p=w.pos[live]
    a=w.a[live]
    tab=T.stack([w.uid[live],w.parent[live],w.age[live],w.gen[live],p,w.body[live],w.water[live],w.hp[live],w.plant[p],w.moist[p],w.mark[p,3],w.hand[live,:,0].sum(1),w.hand[live,:,18].amax(1),w.pressure[live],a[:,0],a[:,1],a[:,2],a[:,21].relu(),a[:,23].relu(),a[:,25:89].relu().mean(1),a[:,89:105].relu().mean(1),a[:,113],w.x[live,3072:3200].mean(1)],1)
    np.save(out/f's{t:05}.npy',tab.cpu().numpy())
    vals=z.sum(0).tolist()
    d=dict(elapsed=t,t=w.t,pop=len(live),births=w.births,deaths=w.deaths,initial=int((w.alive&(orig==w.uid)).sum()),
        plant=float(w.plant.mean()),moist=float(w.moist.mean()),marks=float(w.mark[:,3].mean()),
        maxgen=int(w.gen[live].max()) if len(live) else -1,seconds=time.perf_counter()-start,
        **dict(zip(['agent_time','harvest','work','joins','transfers','pressure','moving','energy0','water0','carrying','wear'],vals)))
    log('history',d)
    z.zero_()
    if t%500==0:print(branch,t,d['pop'],d['births'],d['deaths'],round(d['plant'],3),round(d['moist'],3),round(d['seconds'],1),flush=True)
    if t%1000==0:
        for layer in ['world','plant','water','trace']:
            (out/f'{layer}{t}.png').write_bytes(base64.b64decode(raster(w,layer)))
    if t in [0,4000,8000,12000] and len(live):
        idx=live[rng.choice(len(live),min(len(live),1536),replace=False)]
        T.save(dict(uid=w.uid[idx].cpu(),genes=w.genome[idx].cpu()),out/f'genes{t}.pt')
    return len(live)
sample(0)
for t in range(1,12001):
    prev=w.pos
    alive=w.alive.clone()
    w.step()
    z.add_(T.stack([alive,w.harvest,w.work,w.joined,w.transfers>0,w.pressure*alive,(prev!=w.pos)&alive,(w.body<=0)&alive,(w.water<=0)&alive,(w.hand[:,:,18]>0).any(1)&alive,w.wear],1))
    if w.events:
        with (out/'events.jsonl').open('a') as f:f.writelines(json.dumps(e)+'\n' for e in w.events)
        w.events.clear()
    if t%100==0:sample(t)
w.save(out/'state.pt')
print('complete',branch,w.t,time.perf_counter()-start,flush=True)


