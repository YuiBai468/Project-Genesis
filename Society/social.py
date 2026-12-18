from pathlib import Path
import numpy as np,json,sys,csv
sys.path.insert(0,'../Glottis')
from turns import neighbours,lookup,dist
src=Path('../Glottis/fresh')
fam=np.load('../Signals/fam.npy');par=np.zeros_like(fam)
for l in open(src/'events.jsonl'):
 e=json.loads(l)
 if e[0]=='birth':par[e[2]]=e[3]
def local(r,ij,L):
 p=r['p'];g=(p%384//L)+(p//384//L)*(384//L)
 n=np.bincount(g,minlength=(384//L)**2)
 f=(fam[r['uid']]==966)
 s=np.bincount(g,f,minlength=len(n))
 # probability of same founder within shuffled blocks for each edge
 x,y=g[ij].T
 return (s[x]*(s[y]-(x==y).astype(float))+(n[x]-s[x])*(n[y]-s[y]-(x==y).astype(float)))/(n[x]*(n[y]-(x==y).astype(float)))
def delta(p,q):
 return np.stack([((p%384-q%384+192)%384-192),((p//384-q//384+192)%384-192)],-1)
parts=[]
def process(t,q):
 r=q[2];u=r['uid'];ids=neighbours(r)
 idx=np.empty(len(fam),int);idx[u]=np.arange(len(u));ij=idx[ids]
 p=r['p'][ij];a,b=ids.T;P,Q=par[a],par[b]
 kin=(P==b)|(Q==a)|((P==Q)&(P>0))
 same=fam[a]==fam[b]
 n=np.bincount(ij.ravel(),minlength=len(r))
 prev=[];alive=np.ones(len(a),bool)
 for j in [0,1,3,4]:
  v,ok=lookup(q[j],ids);alive&=ok.all(1);prev.append(v['p'])
 d0,d1,d3,d4=[dist(*v.T) for v in prev];dd=dist(*p.T)
 # undirected spatial pairs
 loc=(fam[u]==966).mean()
 z=[t,len(r),len(a),same.sum(),kin.sum(),(loc**2+(1-loc)**2)*len(a),local(r,ij,16).sum(),local(r,ij,8).sum(),(n==0).sum()]
 mask=alive&~kin
 speed=abs(delta(p,prev[1])).max(2).mean(1)
 density=n[ij].mean(1)
 age=r['age'][ij].min(1)
 # strata within 1000 steps; same lineage, distance, local crowding, activity, age
 group=((((((t//1000)*2+same)*3+dd)*3+np.digitize(density,[3,6]))*3+np.digitize(speed,[2,4]))*3+np.digitize(age,[60,160]))
 group=group*4+np.digitize(d1,[4,6,9])
 z.extend([local(r,ij,8)[~kin].sum(),same[~kin].sum()])
 # movement follow: A's previous displacement against B's next displacement, compared to movements of other local animals.
 move0=delta(p,prev[1]);move1=delta(prev[2],p)
 def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1)
 c0=unit(move0);c1=unit(move1)
 valid=mask&(np.linalg.norm(move0,axis=-1)>0).all(1)&(np.linalg.norm(move1,axis=-1)>0).all(1)
 score=((c0[:,0]*c1[:,1]).sum(1)-(c0[:,1]*c1[:,0]).sum(1))
 parts.append((a[valid],b[valid],score[valid],np.full(valid.sum(),t)))
 z.extend([valid.sum(),(c0*c1[:,::-1]).sum(2)[valid].mean(1).sum(),(c0*c0[:,::-1]).sum(2)[valid].mean(1).sum()])
 for cond in [mask&(d1>2),mask]:
  pos=cond&(d0<=2);neg=cond&(d0>2)
  for y in [pos,neg]:
   z.extend([y.sum(),(y&(d4<=2)).sum(),(y&(d3>2)&(d4<=2)).sum()])
 for k,sub in enumerate([mask&(d1>2),mask]):
  g=group[sub];yes=d0[sub]<=2
  for key,v in enumerate([yes,yes&(d4[sub]<=2),~yes,~yes&(d4[sub]<=2),yes&(d3[sub]>2)&(d4[sub]<=2),~yes&(d3[sub]>2)&(d4[sub]<=2)]):
   tab[k,key]+=np.bincount(g[v],minlength=60000)
 return z
tab=np.zeros((2,6,60000),dtype='i8')
q=[]
with open('space.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('t n edges same kin global local16 local8 isolated local8ex sameex moving lagdot syncdot returnN return20 returnGap newN new20 newGap priorN prior20 priorGap noneN none20 noneGap'.split())
 for t in range(16000,24000,100):
  with np.load(src/f'streams/frame{t:05}.npz') as d:
   a=d['data'];p=d['ptr']
   for j in range(0,100,10):
    q.append(a[p[j]:p[j+1]].copy())
    if len(q)==5:
     w.writerow(process(t+j-20,q));q.pop(0)
  if t%1000==0:print(t,flush=True)
np.save('strata.npy',tab)

i,j,x,t=map(np.concatenate,zip(*parts))
i,j,x,t=np.r_[i,j],np.r_[j,i],np.r_[x,-x],np.r_[t,t]
# Aggregate all sightings per directed pair. Split by partner identity.
key=i.astype('int64')*500000+j
u,ind,inv,n=np.unique(key,return_index=True,return_inverse=True,return_counts=True)
x=np.bincount(inv,x)/n
a=i[ind];b=j[ind];rng=np.random.default_rng(778)
with open('lead.csv','w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['split','eligible','correlation','heldoutTopDecile','heldoutOthers'])
 for rep in range(50):
  group=rng.integers(2,size=len(fam))[b]
  count=[];mean=[]
  for k in (0,1):
   v=group==k
   c=np.bincount(a[v],minlength=len(fam))
   count.append(c);mean.append(np.bincount(a[v],x[v],minlength=len(fam))/c.clip(1))
  ok=(count[0]>=4)&(count[1]>=4)
  xx,yy=[r[ok] for r in mean]
  top=xx>=np.quantile(xx,.9)
  wr.writerow([rep,len(xx),np.corrcoef(xx,yy)[0,1],yy[top].mean(),yy[~top].mean()])
print(len(u)//2,np.quantile(n,[.5,.9,.99,1]))
