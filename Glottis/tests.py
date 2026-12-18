from engine import World,Config,T,P
from observe import extract
from robust import test
import numpy as np,tempfile
from pathlib import Path
w=World(Config(n=100,capacity=140,side=40,device='cpu',seed=50,pressure_level=1))
T.set_num_threads(2)
assert P+49==96292
g=w.gate_gene.clone()
w.gate_head[0].zero_();w.gate_head[0,48]=-2
w.gate_head[1].zero_();w.gate_head[1,48]=2
w.step()
assert w.gate[0]==0 and w.voice_cost[0]==0 and w.gate[1]>0 and w.voice_cost[1]>0
assert not w.a[0,25:89].any() and T.equal(g,w.gate_gene)
assert extract(w,1)['gate'][0]==0
assert T.equal(w.reward[:100],T.full((100,),.01))
w.step()
assert (w.gate_head[2:100]-g[2:100]).abs().max()>0
assert T.equal(g,w.gate_gene)
w.c.mutation=0.
w.body[1]=1.3;w.age[1]=45;w.water[1]=1.;w.a[1,113]=1.
w.heading[1]=0;cell=w.near(w.pos[1:2],T.tensor([4]))
while w.occ[cell]>=0:
    w.pos[1]+=1;cell=w.near(w.pos[1:2],T.tensor([4]))
w.rock[cell]=False;w.obj[cell]=0
w.replace(w.i==0)
assert w.parent[0]==2 and T.equal(w.gate_gene[0],g[1]) and T.equal(w.gate_head[0],g[1])
assert not w.gate_trace[0].any()
with tempfile.TemporaryDirectory() as f:
    p=Path(f)/'state.pt';w.save(p);b=World.load(p)
    for i in range(5):w.step();b.step()
    assert T.equal(w.rng.get_state(),b.rng.get_state())
    for k,v in vars(w).items():
        if isinstance(v,T.Tensor):assert T.equal(v,getattr(b,k)),k
x=np.arange(10)[None,:]%2==0
assert np.all(test(x,~x)[:,0]==[0,9,8,0])
assert np.all(test(x,x)[:,0]==[5,0,0,0])
print('PASS: 96292, physical closure, zero cost, positive cost, UI readout, reward, TD, inheritance, trace reset, CPU restore+5, aligned motif counts')

