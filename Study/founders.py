"""Validate the initial state by replay before using founding behavior as a predictor."""
import numpy as np,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'Genesis'))
from engine import World,Config,T
d=root/'data'
w=World(Config(**json.loads((d/'settings.jsonl').read_text())))
x=np.load(d/'s00000.npy')
assert np.array_equal(x[:,4],w.pos[:10000].cpu().numpy())
initial=w.head[:10000,[21,23,113,25],48].clone()
series=[]
for t in range(1,101):
    w.step()
    if t<=31:
        a=w.a[:10000]
        series.append(T.stack([a[:,21].relu(),a[:,23].relu(),a[:,113],a[:,25:89].relu().mean(1),a[:,89:105].relu().mean(1),
                 w.harvest[:10000],w.pressure[:10000],w.body[:10000],w.water[:10000]],1))
x=np.load(d/'s00100.npy')
for j,key in [(0,'uid'),(4,'pos'),(5,'body'),(6,'water'),(7,'hp')]:
    assert np.array_equal(x[:,j],getattr(w,key).cpu().numpy()),key
m=T.stack(series).mean(0)
np.save(d/'founders.npy',T.cat([initial,m],1).cpu().numpy())
print('replay at t=100 matches ids, location, energy, hydration and health',m.shape)
