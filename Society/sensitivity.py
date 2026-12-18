import numpy as np,csv
def read(s):return np.genfromtxt(s+'.csv',names=True,delimiter=',')
a=read('space');assert len(a)==796 and a['edges'].sum()==1788976
z=np.load('strata.npy')[0];n,x,m,y,r,s=z
assert n.sum()==46642 and m.sum()==1069130 and x.sum()==2980 and y.sum()==60514
def effect(mask):
 w=mask*n*m/(n+m).clip(1)
 return [100*np.average(i/n.clip(1)-j/m.clip(1),weights=w) for i,j in [(x,y),(r,s)]]
with open('sensitivity.csv','w',newline='') as f:
 out=csv.writer(f);out.writerow(['omitted','delta20_pp','delta_gap_pp'])
 for k in [-1,*range(16,24)]:
  v=effect(np.arange(len(n))//648!=k)
  print(k,*np.round(v,5));out.writerow([k,*v])
print('raw',100*(x.sum()/n.sum()-y.sum()/m.sum()),'included',n[m>0].sum(),m[n>0].sum())
t=read('timeline');t=t[t['start']>=12000]
for k in ['ab','aba','gap','loudaba']:
 print(k,t[k].sum(),t[k+'Base'].sum(),100*(t[k].sum()/t[k+'Base'].sum()-1))
for l in [4,8]:
 b=read('stops');b=b[(b['family']==0)&(b['length']==l)&(b['step']>=l)]
 print(l,100*(b['stop']-b['baseline']))
print('events',a['returnGap'].sum(),a['newGap'].sum())
