import numpy as np,csv
rng=np.random.default_rng(88)
with open('earlyeffects.csv','w',newline='') as file:
 w=csv.writer(file);w.writerow('stim source listener n measure mean lo hi'.split())
 for name in ['play','moisture']:
  a=np.genfromtxt('early'+name+'.csv',names=True,delimiter=',')
  for src,lis in [(0,0),(966,966),(966,8223),(8223,966),(8223,8223)]:
   b=a[(a['source']==src)&(a['listener']==lis)] if src else a
   blocks,ix=np.unique((b['time']-20000)//200,return_inverse=True)
   k=rng.integers(len(blocks),size=(5000,len(blocks)))
   n=np.bincount(ix)[k].sum(1)
   for key in ['approach','intake','drink','gate']:
    x=b[key];delta=np.bincount(ix,x)[k].sum(1)/n
    vals=[x.mean(),*np.quantile(delta,[.025,.975])]
    w.writerow([name,src,lis,len(b)//(1 if src else 2),key,*vals])
    if not src or key=='approach' or key==('drink' if name=='moisture' else 'intake'):print(name,src,lis,key,np.round(np.array(vals)*1e6,1))
