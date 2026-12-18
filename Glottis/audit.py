from engine import World,T
from pathlib import Path
import json,numpy as np
root=Path('fresh')
w=World.load(root/'state.pt')
h=json.loads((root/'history.jsonl').read_text().splitlines()[-1])
assert w.t==h['t']==24000 and w.births==h['births'] and w.deaths==h['deaths']
assert int(w.alive.sum())==h['n']==10000+w.births-w.deaths
assert w.c.seed==42 and w.c.pressure_level==1
assert all(bool(T.isfinite(v).all()) for v in (w.gate,w.gate_gene,w.gate_head,w.gate_trace,w.head,w.hidden))
f=list((root/'streams').glob('frame*.npz'));assert len(f)==240
with np.load(root/'streams/frame23900.npz') as z:
    r=z['data'][z['ptr'][-2]:];assert z['t'][-1]==23999
    live=w.i[w.alive&(w.age>0)]
    ids=w.uid[live].cpu().numpy()
    i=r['uid'].argsort()
    j=i[np.searchsorted(r['uid'][i],ids)]
    assert np.array_equal(r['uid'][j],ids) and np.array_equal(r['gate'][j],w.gate[live].cpu().numpy())
print('PASS: checkpoint, config, gates, frame count, last actions and census',h)

