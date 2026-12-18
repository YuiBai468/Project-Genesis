import numpy as np,csv
from scipy.stats import rankdata
d=np.load('sources.npz')
t,f,p,y,v,age,uid=[d[k] for k in 't f p y v age id'.split()]
m=d['one']&np.isin(f,[966,8223])
train=m&(t<20000);test=m&(t>=20000)&~np.isin(uid,uid[train])
print('test speakers',len(np.unique(uid[test])))
# least squares + ridge on standardized features, fixed penalty
def fit(x,a,b,target):
 z=x[a].astype(float);mu=z.mean(0);sd=z.std(0).clip(.00001);z=(z-mu)/sd
 avg=target[a].mean(0)
 w=np.linalg.solve(z.T@z+100*np.eye(z.shape[1]),z.T@(target[a]-avg))
 return (x[b]-mu)/sd@w+avg
def auc(pred,tar):
 n=tar.sum()
 return (rankdata(pred)[tar].sum()-n*(n+1)/2)/(n*(len(tar)-n))
base=np.c_[np.log1p(age),age<32,age>200,f==966,*[fn(2*np.pi*t/c) for c in [320,1600] for fn in [np.sin,np.cos]]]
amp=np.c_[p,p**2,np.log1p(100*p),p==0]
norm=v/p.clip(1e-10)[:,None]
with open('probe.csv','w',newline='') as file:
 out=csv.writer(file);out.writerow('train test ntrain ntest target baseR2 audioR2 baseAUC audioAUC'.split())
 for l,r in [(0,0),(966,966),(8223,8223),(966,8223),(8223,966)]:
  for kind in ['amp','spectrum']:
   keep=(p>0) if kind=='spectrum' else (p>=0)
   a=train&keep&((f==l)|(l==0));b=test&keep&((f==r)|(r==0))
   for k,key in enumerate(['energy','water','plant','soil']):
    x=base if k<2 else np.c_[base,y[:,:2],y[:,5-k]]
    if kind=='spectrum':x=np.c_[x,amp]
    tar=np.c_[y[:,k],y[:,k]>[.5,1,.1,.5][k]].astype(float)
    v0=fit(x,a,b,tar);v1=fit(np.c_[x,norm if kind=='spectrum' else amp],a,b,tar)
    truth=tar[b]
    vals=[1-((truth[:,0]-pred[:,0])**2).mean()/truth[:,0].var() for pred in (v0,v1)]+[auc(pred[:,1],truth[:,1]>0) for pred in (v0,v1)]
    out.writerow([l,r,a.sum(),b.sum(),kind+'_'+key,*vals])
    if not l or key=='plant':print(l,r,kind,key,*np.round(vals,5))

