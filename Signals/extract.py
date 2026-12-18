from pathlib import Path
import numpy as np,json
src=Path('../Glottis/fresh')
fam=np.arange(400000)
for line in open(src/'events.jsonl'):
 e=json.loads(line)
 if e[0]=='birth':fam[e[2]]=fam[e[3]]
np.save('fam.npy',fam)
rows=[]
for t in range(12000,24000,100):
 with np.load(src/f'streams/pair{t:05}.npz') as d:
  m=d['who'];v=d['voice'];c=d['ctx'];a=d['act'];times=d['t']
  # one sample per source per time
  _,i=np.unique(times.astype('int64')*500000+m[:,1],return_index=True)
  u=np.zeros(len(m),bool);u[i]=True
  p=v.mean(1)
  rows.append([times,m[:,1],fam[m[:,1]],m[:,5],p,u,c[:,:4],v,a[:,:,21].clip(0),a[:,:,23].clip(0),d['gates'][:,:,0]])
np.savez('sources.npz',**dict(zip('t id f age p one y v eat drink gate'.split(),map(np.concatenate,zip(*rows)))))
print(len(np.concatenate([r[0] for r in rows])))
