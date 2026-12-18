"""Independent postprocessing. No calls into World. Time is indexed by pre-action state."""
import numpy as np,json,sys,time,csv
from pathlib import Path
root=Path(__file__).resolve().parent
obs=root/'fresh'
data=obs/'streams'
out=root/'tables'
out.mkdir(exist_ok=True)
def dist(p,q):
    dx=abs(p%384-q%384);dy=abs(p//384-q//384)
    return np.maximum(np.minimum(dx,384-dx),np.minimum(dy,384-dy))
def lookup(r,ids):
    u=r['uid'];i=u.argsort()
    k=i[np.minimum(np.searchsorted(u[i],ids),len(i)-1)]
    return r[k],u[k]==ids
def neighbours(r):
    p=r['p'];grid=np.full(384**2,-1,dtype='i4');grid[p]=np.arange(len(p))
    rows=[]
    for y in range(3):
        for x in range(1 if not y else -2,3):
            k=grid[((p//384+y)%384)*384+(p%384+x)%384]
            a=np.flatnonzero(k>=0)
            rows.append(np.stack([a,k[a]],1))
    return r['uid'][np.concatenate(rows)]
def windows(seq,t):
    ids=neighbours(seq[0])
    for j in (9,5):
        r,ok=lookup(seq[j],ids)
        ids=ids[ok.all(1)&(dist(*r['p'].T)<=3)]
    good=np.ones(len(ids),bool);power=[]
    for r in seq:
        z,ok=lookup(r,ids)
        good&=ok.all(1)&(dist(*z['p'].T)<=3)
        power.append(z['power'])
    return ids[good],np.stack(power,2)[good],np.full(good.sum(),t)
def scores(a,b):
    # ordered pair pooled both directions. Strict consecutive exclusive turns, then gap response.
    x=a&~b;y=b&~a
    aba=(x[:,:-2]&y[:,1:-1]&x[:,2:])|(y[:,:-2]&x[:,1:-1]&y[:,2:])
    gap=(x[:,:-2]&~(a|b)[:,1:-1]&y[:,2:])|(y[:,:-2]&~(a|b)[:,1:-1]&x[:,2:])
    return np.array([(a&b).sum(),(x[:,:-1]&y[:,1:]).sum()+(y[:,:-1]&x[:,1:]).sum(),aba.sum(),gap.sum()])
def pair_stats(p):
    z={}
    if not p.exists():return z
    with np.load(p) as d:
        g=d['gates'];voice=d['voice'].mean(1)
        keep=voice>0
        z['routes']=len(keep)
        for prefix,mask in [('active',keep),('strong',voice>.02),('silent',~keep)]:
            v=g[mask];z[prefix]=len(v)
            for j,key in enumerate(['cut','shuffle','swap'],1):
                a=v[:,0,1];b=v[:,j,1]
                z[prefix+key+'Up']=((a>0)&(b==0)).sum()
                z[prefix+key+'Down']=((a==0)&(b>0)).sum()
                z[prefix+key+'Mu']=(v[:,0,0]-v[:,j,0]).sum(dtype=float)
                z[prefix+key+'Abs']=abs(v[:,0,0]-v[:,j,0]).sum(dtype=float)
        assert not z['silentcutAbs']
    return z
def chunk(t):
    with np.load(data/f'frame{t:05}.npz') as d:
        a=d['data'];ptr=d['ptr'];assert np.array_equal(d['t'],np.arange(t,t+100))
    seq=[a[i:j] for i,j in zip(ptr,ptr[1:])]
    assert np.isfinite(a['mu']).all() and np.array_equal(a['power']==0,a['gate']==0)
    z=dict(t=t,n=len(a),first=len(seq[0]),closed=(a['gate']==0).sum(),quiet=(a['power']<=.02).sum(),
           muClosed=(a['mu']<=0).sum(),geneClosed=(a['gene']<=0).sum(),
           drift=abs(a['mu']-a['gene']).sum(dtype=float),cost=a['cost'].sum(dtype=float),power=a['power'].sum(dtype=float))
    for lo,hi in [(0,16),(16,64),(64,256),(256,2401)]:
        r=a[(a['age']>=lo)&(a['age']<hi)]
        for k in ['mu','gene']:z[k+str(lo)]=(r[k]<=0).sum()
        z['age'+str(lo)]=len(r)
    ids,val,ts=map(np.concatenate,zip(*(windows(seq[j:j+10],t+j) for j in range(0,100,10))))
    z['windows']=len(ids)
    for name,threshold in [('',0),('loud',.02)]:
        x,y=(val>threshold).transpose(1,0,2)
        real=scores(x,y);null=np.sum([scores(x,np.roll(y,k,1)) for k in range(1,10)],0)
        for key,r,n in zip(['overlap','ab','aba','gap'],real,null):
            z[name+key]=r;z[name+key+'Null9']=n
    if len(ids):
        x,y=(val>0).transpose(1,0,2)
        score=((x^y)[:,:-1]&(x^y)[:,1:]&(x[:,:-1]^x[:,1:])).sum(1)
        i=score.argmax()
        z.update(sample=int(ts[i]),uid1=int(ids[i,0]),uid2=int(ids[i,1]),A=val[i,0].tolist(),B=val[i,1].tolist(),switches=int(score[i]))
    z.update(pair_stats(data/f'pair{t:05}.npz'))
    return z
if __name__=='__main__':
    for t in range(0,24000,100):
        dest=out/f'{t:05}.json'
        if dest.exists():continue
        while not (data/f'frame{t:05}.npz').exists() or (not (data/f'frame{t+100:05}.npz').exists() and not (obs/'state.pt').exists()):
            if 'watch' not in sys.argv:sys.exit()
            time.sleep(12)
        z=chunk(t)
        dest.write_text(json.dumps(z,default=int))
        if not t%1000:print(t,z['n'],z['windows'],round(z['closed']/z['n'],3),flush=True)

