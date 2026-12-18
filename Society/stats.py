import numpy as np,csv
def read(name):return np.genfromtxt(name+'.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
a=read('space')
def sums(a):
 d={k:a[k].sum() for k in a.dtype.names}
 return [d['edges'],d['n'],d['isolated']/d['n'],*[d[k]/d['edges'] for k in ['same','global','local16','local8']],*[d[k]/(d['edges']-d['kin']) for k in ['sameex','local8ex']],d['lagdot']/d['moving'],d['syncdot']/d['moving']]
with open('spatial.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('start edges agents isolated same global local16 local8 sameex local8ex lag sync'.split())
 for i in [0,*range(16000,24000,1000)]:
  v=sums(a if not i else a[(a['t']>=i)&(a['t']<i+1000)])
  w.writerow([i,*v])
  if not i:print('region',v)
with open('matched.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('start prior control p20 c20 pgap cgap'.split())
 for i in [0,*range(16,24)]:
  z=np.load('strata.npy')[0];n,x,m,y,r,s=z if not i else z[:,i*648:(i+1)*648]
  wt=n*m/(n+m).clip(1)
  row=[i*1000,n.sum(),m.sum(),*[sum(wt*j/k.clip(1))/wt.sum() for j,k in [(x,n),(y,m),(r,n),(s,m)]]]
  w.writerow(row);print('match',i,np.round(row[3:],5))
o=read('offset')
with open('stops.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('family length step stop full baseline'.split())
 for g in [0,966,8223]:
  for l in [4,8]:
   for j in range(16):
    x=o[(o['family']==g)&(o['step']==j)]
    u,v,b=x['open'][x['length']==l].mean(),x['open'][x['length']==16].mean(),x['baseline'].mean()
    w.writerow([g,l,j,u,v,b])
    if g==0 and j-l in [0,1,3,7]:print(l,j,np.round([u,v,b,u-v,u-b],6))
a=read('short')
with open('impact.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('group mode n approach gate vocal absolute move'.split())
 for g in ['all','same','other','unchanged']:
  for mode in ['neither','ear','eye','both']:
   x=a[(a['group']==g)&(a['mode']==mode)]
   n=x['n'].sum();row=[x[k].sum()/n for k in ['approach','gate','vocal','change','moveDiff']]
   w.writerow([g,mode,n,*row]);print(g,mode,n,np.round(row,6))
