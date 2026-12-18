import numpy as np
for f in ['earlymoisture','moisture']:
 a=np.genfromtxt(f+'.csv',names=True,delimiter=',')
 for z in [a['source']==a['listener'],a['source']!=a['listener']]:
  b=a[z];u,i=np.unique(b['time']//200,return_inverse=True);k=np.random.default_rng(80).integers(len(u),size=(5000,len(u)))
  print(f,b['drink'].mean(),np.quantile(np.bincount(i,b['drink'])[k].sum(1)/np.bincount(i)[k].sum(1),[.025,.975]))
 b=a[a['source']==a['listener']];c=a[a['source']!=a['listener']]
 assert np.array_equal(b['time'],c['time'])
 x=b['drink']-c['drink']
 print('difference',x.mean(),np.quantile(np.bincount(i,x)[k].sum(1)/np.bincount(i)[k].sum(1),[.025,.975]))
