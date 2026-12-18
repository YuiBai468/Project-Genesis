import numpy as np,sys,csv
sys.path.insert(0,'../Glottis')
from engine import World,T
d=np.load('sources.npz')
t,f,p,y,v,age=[d[k] for k in 't f p y v age'.split()]
rng=np.random.default_rng(901)
pairs=[]
for fam in [966,8223]:
 mask=d['one']&(t>=16000)&(t<20000)&(f==fam)&(p>.008)&(p<.04)
 for instant in np.unique(t[mask]):
  ids=np.flatnonzero(mask&(t==instant))
  hi=ids[y[ids,3]>.65];lo=ids[y[ids,3]<.2]
  if not len(hi)*len(lo):continue
  x=np.c_[y[:,0],y[:,1],y[:,2],age/300,p*20] if not pairs else x
  dist=abs(x[hi,None]-x[lo]).max(2)
  i,j=np.unravel_index(dist.argmin(),dist.shape)
  if dist[i,j]<.12:pairs.append((hi[i],lo[j]))
print('pairs',len(pairs),flush=True)
w=World.load('../Glottis/fresh/state.pt')
assert w.t==24000
w.ecology();w.sense()
h=w.hidden;st=w.rng.get_state();ears=w.x[:,3072:3200].view(-1,2,64);base=ears.clone()
alive=w.i[w.alive];lf=np.load('fam.npy')[w.uid[alive].cpu().numpy()]
def hear(i,side):
 w.hidden=h;w.rng.set_state(st);ears.copy_(base)
 a=T.tensor(v[i]*(.02/p[i]),device=w.d)
 ears[:,side].add_(.56*a).clamp_(-2,2)
 w.think()
 z=w.a[alive];angle=1.7*z[:,2]*T.pi/4
 lat=(z[:,0]*angle.sin()+z[:,1]*angle.cos())*(side*2-1)
 return T.stack([lat,z[:,21].relu(),z[:,23].relu(),w.gate_mu[alive]],1)
with open('earlymoisture.csv','w',newline='') as fo:
 out=csv.writer(fo);out.writerow('time source listener high low match approach intake drink gate'.split())
 for i,j in pairs:
  delta=sum(hear(i,s)-hear(j,s) for s in (0,1)).cpu().numpy()/2
  for g in [966,8223]:
   out.writerow([t[i],f[i],g,y[i,3],y[j,3],abs(x[i]-x[j]).max(),*delta[lf==g].mean(0)])
print('listeners',np.unique(lf,return_counts=True))
