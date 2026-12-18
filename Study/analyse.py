from pathlib import Path
import json, numpy as np, csv
from collections import Counter,defaultdict
root=Path(__file__).resolve().parent
d=root/'data'
def read(name):
    return [json.loads(s) for s in (d/(name+'.jsonl')).read_text().splitlines() if s.endswith(('}',']'))]
records=read('metrics')
last=min(records[-1]['t'],max(int(f.stem[1:]) for f in d.glob('s?????.npy')))
records=[r for r in records if r['t']<=last]
events=defaultdict(list)
deathage=[]
for e in read('events'):
    if e[1]<=last:
        events[e[1]].append(e)
        if e[0]=='death':deathage.append(e[3])
# Keep actual lifetimes, time of birth, census size and death order.
# Reassign each child's parent to a randomly selected living adult, 100 shuffles.
rng=np.random.default_rng(930)
M=100
n=10001+records[-1]['births']
line=np.zeros((n,M+1),dtype=np.int32)
line[:10001,:]=np.arange(10001)[:,None]
life=set(range(1,10001))
elig=np.zeros(n,dtype=np.int32)
pos=np.full(n,-1,dtype=np.int32)
adult=0
mature=defaultdict(list);mature[32]=list(life)
counts=[]
allrows=[]
previous=None
for t in range(last+1):
    for u in mature[t]:
        if u in life:
            elig[adult]=u;pos[u]=adult;adult+=1
    newborn=[]
    for e in events[t]:
        u=e[2]
        if e[0]=='death':
            life.remove(u)
            if pos[u]>=0:
                adult-=1
                elig[pos[u]]=elig[adult];pos[elig[adult]]=pos[u];pos[u]=-1
        else:
            assert not e[4] and e[3] in life and pos[e[3]]>=0
            line[u,0]=line[e[3],0];newborn.append(u)
    if newborn:
        parents=elig[rng.integers(0,adult,(len(newborn),M))]
        line[newborn,1:]=line[parents,np.arange(1,M+1)]
        life.update(newborn);mature[t+32].extend(newborn)
    if t%100:continue
    row=records[t//100]
    x=np.load(d/f's{t:05}.npy')
    ids=x[:,0].astype(int);p=x[:,4].astype(int)
    assert life==set(ids) and len(ids)==len(set(p))==row['n']
    founder=line[ids,0]
    census=np.bincount(founder,minlength=10001)
    counts.append(census)
    null=[np.count_nonzero(np.bincount(line[ids,r])) for r in range(1,M+1)]
    grid=np.full(384**2,-1);grid[p]=np.arange(len(p))
    near=np.stack([grid[p//384*384+(p%384+1)%384],grid[(p+384)%(384**2)]])
    _,i=np.where(near>=0);j=near[near>=0]
    old=(x[i,2]>=200)&(x[j,2]>=200)
    active=x[:,2]>0
    edges=set((np.minimum(ids[i],ids[j])*1000000+np.maximum(ids[i],ids[j])).tolist())
    repeat=len(edges&previous) if previous else 0
    previous=edges
    co=(founder[i]==founder[j])
    a=x[active]
    res={k:v for k,v in row.items() if type(v) in (int,float)}
    res.update(clans=int((census>0).sum()),neutral=float(np.median(null)),lo=float(np.percentile(null,2.5)),
        hi=float(np.percentile(null,97.5)),top=int(census.max()),leader=int(census.argmax()),top10=int(np.sort(census)[-10:].sum()),
        effective=float(len(p)**2/(census**2).sum()),same=int(co.sum()),pairs=len(i),repeated=repeat,
        oldsame=int(co[old].sum()),oldpairs=int(old.sum()),expected=float((census*(census-1)).sum()/(len(ids)*(len(ids)-1))),
        avg_gen=float(x[:,3].mean()),energy=float(x[:,5].mean()),water=float(x[:,6].mean()),
        stationary=float((np.linalg.norm(a[:,14:16],axis=1)<.1).mean()) if len(a) else 0.,
        mature=int((x[:,2]>=200).sum()),lowWater=float((x[:,6]<.1).mean()))
    for col,key in [(17,'eat'),(18,'drink'),(19,'voice'),(20,'scent'),(21,'paint'),(22,'erase'),(23,'desire')]:
        res[key]=float(a[:,col].mean()) if len(a) else 0.
    allrows.append(res)
    if t%1200==0 or t==last:
        print(t,*[f'{k}={res[k]:.4g}' for k in ['clans','neutral','top','leader','avg_gen','energy','water','eat','drink','desire','same','pairs','repeated']])
def save(name,rows):
    with (d/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader();wr.writerows(rows)
save('history',allrows)
order=np.argsort(-counts[-1])[:12]
save('families',[dict(t=t*100,**{'F'+str(i):int(c[i]) for i in order}) for t,c in enumerate(counts)])
if deathage:print('death ages',np.percentile(deathage,[10,50,90]),'deaths',len(deathage))

if (d/'founders.npy').exists():
    f=np.load(d/'founders.npy')
    metrics=['eatBias','drinkBias','birthBias','voice0Bias','eat31','drink31','birth31','voice31','scent31','harvest31','pressure31','energy31','water31']
    qc=[]
    for t in sorted({q for q in [2400,6000,last] if q<=last}):
        c=counts[t//100][1:]
        for i,name in enumerate(metrics):
            for quartile,idx in enumerate(np.array_split(f[:,i].argsort(kind='stable'),4)):
                qc.append(dict(step=t,measure=name,quartile=quartile+1,n=len(idx),min=float(f[idx,i].min()),max=float(f[idx,i].max()),
                    represented=int((c[idx]>0).sum()),members=int(c[idx].sum())))
    save('quartiles',qc)
    for key in metrics:
        print(key,[(q['represented'],q['members']) for q in qc if q['measure']==key and q['step']==last])
    np.savez_compressed(d/'ancestry.npz',origins=line[:,0],census=np.array(counts))
