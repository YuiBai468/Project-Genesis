from pathlib import Path
import numpy as np, csv, json, base64
root=Path(__file__).resolve().parent
d=root/'data'
def readcsv(name):
    with (d/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return [{k:v if k=="measure" else float(v or 0) for k,v in r.items()} for r in csv.DictReader(f)]
def read(name):
    fp=d/(name+'.jsonl')
    return [json.loads(l) for l in fp.read_text().splitlines() if l.endswith(('}',']'))] if fp.exists() else []
history=readcsv('history')
h=history[-1];last=int(h['t'])
c=np.load(d/'ancestry.npz')['census']
f=np.load(d/'founders.npy')
rootids=np.load(d/'ancestry.npz')['origins']
q=readcsv('quartiles')
def bygroup(k,t=last):
    return [int(a['members']) for a in q if a['measure']==k and a['step']==t]
def qranks(k):
    r=np.empty(10000,int)
    r[f[:,k].argsort(kind='stable')]=np.arange(10000)//2500
    return r
g1,g2=qranks(4),qranks(6)
matrix=np.bincount(4*g1+g2,weights=c[-1,1:],minlength=16).reshape(4,4).astype(int)
numbers=np.bincount(4*g1+g2,minlength=16).reshape(4,4)
def read_group(name,phase,group,cond='control'):
    return [r for r in read(name+str(phase)) if r['group']==group and r.get('condition','control')==cond]
def garden(group,cond='control',key='survivors',phase=12000):
    return np.array([r[key] for r in read_group('garden',phase,group,cond)])
def race(group,key='remaining',phase=12000):
    return np.array([r[key] for r in read_group('contest',phase,group)])
def pct(x):return f'{100*x:.1f}%'
def num(x):return f'{int(x):,}'
death=[r[3] for r in read('events') if r[0]=='death' and r[1]<=last]
counts=np.diff([x['deaths'] for x in history])
largest=int(h['leader'])
peak=np.argmax(counts)
def cluster(t):
    x=np.load(d/f's{t:05}.npy');ids=x[:,0].astype(int);p=x[:,4].astype(int)
    m=rootids[ids]==largest
    pos=p[m];k=len(pos)
    if k<=1:return 0
    def sd(axis):
        v=np.abs(axis[:,None]-axis[None,:])
        return np.minimum(v,384-v)**2
    # deterministic sample if dominant
    pos=pos[::max(1,k//750)]
    r=np.sqrt(sd(pos//384)+sd(pos%384))
    return np.median(r[np.triu_indices(len(pos),1)])
if __name__=='__main__':
    print('End',h)
    print('peak deaths',(peak+1)*100,counts[peak],np.percentile(death,[25,50,75]))
    print('distribution',matrix,numbers,sep='\n')
    print('by age',[(t,bygroup('eat31',t),bygroup('birth31',t)) for t in [2400,6000,last]])
    print('largest',largest,f[largest-1],c[::10,largest],cluster(last))
    for phase in [2400,6000,12000]:
        for group in ['random','ancestor','current']:
            print(phase,group,'contest',race(group,phase=phase),'survivors',[garden(group,k,phase=phase).tolist() for k in ['control','block','shuffle','bare']])


