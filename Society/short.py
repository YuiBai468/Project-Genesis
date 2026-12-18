import sys,csv,numpy as np
sys.path.insert(0,'../Glottis')
from engine import World,T
w=World.load('../Glottis/fresh/state.pt');assert w.t==24000
vec=T.tensor(sorted([(x,y) for x in range(-3,4) for y in range(-3,4) if x or y],key=lambda v:v[0]**2+v[1]**2),device=w.d)
fam=T.tensor(np.load('../Signals/fam.npy').astype('int64'),device=w.d)
with open('short.csv','w',newline='') as file:
 out=csv.writer(file);out.writerow('t group mode n approach gate vocal change moveDiff'.split())
 for t in range(256):
  w.ecology();w.deciding=True;w.sense()
  hidden=w.hidden;st=w.rng.get_state()
  x=w.x[:,:3200].clone();h=w.heading.round().long()%8
  occ=w.occ;w.occ=T.full_like(occ,-1);w.fast.camera(w,h);w.occ=occ
  blank=w.x[:,:3072].clone()
  noise=x[:,3072:]-w.sound[w.near(w.pos[:,None],h[:,None]+T.tensor([6,2],device=w.d))].flatten(1)
  people=occ[w.offset(w.pos[:,None],vec)]
  valid=people>=0
  k=valid.long().argmax(1)
  d=vec[k];target=people[w.i,k]
  alone=(valid.sum(1)==1)&w.alive
  see=(x[:,:3072]!=blank).any(1)
  same=fam[w.uid]==fam[w.uid[target]]
  theta=T.atan2(d[:,1].float(),d[:,0].float())-w.heading*T.pi/4
  results=[]
  for eye,ear in [(0,0),(0,1),(1,0),(1,1)]:
   w.x[:,:3072]=x[:,:3072] if eye else blank
   w.x[:,3072:3200]=x[:,3072:] if ear else noise
   w.hidden=hidden;w.rng.set_state(st);w.think()
   a=w.a;angle=theta-a[:,2]*(1.7*T.pi/4)
   approach=a[:,0]*angle.cos()+a[:,1]*angle.sin()
   results.append(T.stack([approach,T.special.ndtr(w.gate_mu/.1),a[:,25:89].relu().mean(1),a[:,0],a[:,1]],1))
  assert T.equal(w.x[:,:3200],x)
  z=T.stack(results);change=z-z[-1:]
  z=T.cat([z[:,:,:3],change[:,:,:1].abs(),change[:,:,3:].norm(dim=2,keepdim=True)],2)
  for label,mask in [('same',alone&same&see),('other',alone&~same&see),('all',w.alive),('unchanged',w.alive&~see)]:
   sub=z[:,mask]
   if label=='unchanged':assert not sub[1,:,3:].any()
   for mode,row in zip(['neither','ear','eye','both'],sub.sum(1).cpu().numpy()):out.writerow([w.t,label,mode,sub.shape[1],*row])
  w.transmit();dead=w.act();w.learn(dead);w.replace(dead)
  for e in w.events:
   if e[0]=='birth':fam[e[2]]=fam[e[3]]
  w.events.clear()
  w.wall=w.rock|(w.obj[:,0]>.96);w.t+=1
print(w.t,int(w.alive.sum()),w.births,w.deaths)
