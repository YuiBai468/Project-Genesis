"""Read-only, repeated sensory clamp. Compare signal offsets with never-on and sustained conditions."""
import sys,numpy as np,csv
sys.path.insert(0,'../Glottis')
from engine import World,T
w=World.load('../Glottis/fresh/state.pt');assert w.t==24000
w.ecology();w.sense()
initial=w.hidden;st=w.rng.get_state();ears=w.x[:,3072:3200].view(-1,2,64);base=ears.clone()
alive=w.i[w.alive];lf=np.load('../Signals/fam.npy')[w.uid[alive].cpu().numpy()]
d=np.load('../Signals/sources.npz')
valid=np.flatnonzero(d['one']&(d['t']>=20000)&(d['p']>.01)&(d['p']<.035))
v=d['v'];rng=np.random.default_rng(417)
def test(z,length):
 w.hidden=initial;w.rng.set_state(st);o=[]
 for k in range(16):
  ears.copy_(base)
  if k<length:ears[alive]=(ears[alive]+z).clamp(-2,2)
  w.think()
  o.append(T.special.ndtr(w.gate_mu[alive]/.1))
 return T.stack(o).cpu().numpy()
ref=test(None,0)
with open('offset.csv','w',newline='') as f:
 out=csv.writer(f);out.writerow('repeat length family step n open baseline'.split())
 for rep in range(24):
  sample=v[rng.choice(valid,len(alive))];sample=sample*.02/sample.mean(1,keepdims=True)
  z=np.zeros((len(alive),2,64),'f');z[np.arange(len(alive)),rng.integers(0,2,len(alive))]=sample*.56
  z=T.as_tensor(z,device=w.d)
  full=test(z,16)
  for length in [4,8,16]:
   a=test(z,length) if length!=16 else full
   assert np.array_equal(a[:length],full[:length])
   for g in [0,966,8223]:
    m=(lf==g)|(g==0)
    for i in range(16):out.writerow([rep,length,g,i,m.sum(),a[i,m].mean(dtype=float),ref[i,m].mean(dtype=float)])
print('PASS 24 repeated playback panels, prefix equality')
