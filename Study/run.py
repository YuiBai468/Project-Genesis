from pathlib import Path
import sys,time,json,base64
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'Genesis'))
from engine import *
from observe import Observer,raster
cfg=json.loads((root.parent/'Genesis/p40-q8.json').read_text(encoding='utf-8-sig'))
cfg.update(sample=100,panel=0)
w=World(Config(**cfg))
out=root/'data';out.mkdir()
o=Observer(out)
o.log('settings',asdict(w.c))
start=time.perf_counter()
for step in range(12001):
    if step:
        w.step();o.record(w)
    else:o.sample(w)
    if step%100==0:
        live=w.i[w.alive]
        p=w.pos[live];a=w.a[live]
        table=T.stack([w.uid[live],w.parent[live],w.age[live],w.gen[live],p,w.body[live],w.water[live],w.hp[live],w.plant[p],w.moist[p],w.mark[p,3],w.hand[live,:,0].sum(1),w.hand[live,:,18].amax(1),w.pressure[live],a[:,0],a[:,1],a[:,2],a[:,21].relu(),a[:,23].relu(),a[:,25:89].relu().mean(1),a[:,89:105].relu().mean(1),a[:,110].relu(),a[:,111].relu(),a[:,113],w.x[live,3072:3200].mean(1)],1)
        np.save(out/f's{step:05}.npy',table.cpu().numpy())
        print(step,len(live),w.births,w.deaths,o.history[-1]['gen'],round(time.perf_counter()-start,1),flush=True)
        if step%1000==0:
            for layer in ['world','plant','trace']:
                (out/f'{layer}{step}.png').write_bytes(base64.b64decode(raster(w,layer)))
        if step in [2400,6000,12000]:
            w.save(root/f'state{step}.pt')
        if not len(live):break
print('complete',time.perf_counter()-start)
