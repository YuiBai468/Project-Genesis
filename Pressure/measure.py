"""Observational comparison. Reads saved samples only; never calls the simulation."""
from pathlib import Path
import csv,json,math
import numpy as np
from collections import defaultdict,Counter
root=Path(__file__).resolve().parent
high=root/'stress'
low=root.parent/'Study'/'data'
def lines(p):
    with p.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.endswith('\n') and line.strip(): yield json.loads(line)
def save(p,arr):
    with (root/p).open('w',encoding='utf-8-sig',newline='') as f:
        obj=csv.DictWriter(f,fieldnames=list(arr[0]))
        obj.writeheader();obj.writerows(arr)
def rain(p,t):
    a=2*np.pi*max(0,t-1)/1600
    x=p%384*(2*np.pi/384);y=p//384*(2*np.pi/384)
    return np.clip(.50+.36*np.cos(2*x+a+1.4*np.sin(3*y))+.23*np.sin(2*y-2*a+.8*np.sin(x))+.13*np.cos(a),0,1)
def avg(a):
    return float(np.mean(a)) if len(a) else float('nan')
def ratio(x,y):
    return float(x/y) if y else float('nan')
def compare(folder,label,last):
    hi=label=='stress'
    rec=list(lines(folder/('history.jsonl' if hi else 'metrics.jsonl')))
    logs=defaultdict(list);endtimes=[];birthtime={u:0 for u in range(1,10001)}
    for e in lines(folder/'events.jsonl'):
        if e[1]>last:break
        logs[e[1]].append(e)
        if e[0]=='death':endtimes.append(e[3])
        else:birthtime[e[2]]=e[1]
    line=np.arange(max(birthtime)+1)
    alive=set(range(1,10001))
    stats=[];prev=None;edges=set();births=deaths=atime=0
    lifespan=[];popmin=10000;popmax=10000;mins=0;full=0;changes=[]
    for t in range(last+1):
        if t:atime+=len(alive)
        for e in logs[t]:
            if e[0]=='birth':
                assert e[3] in alive and not e[4] and t-birthtime[e[3]]>=32
                line[e[2]]=line[e[3]]
                alive.add(e[2]);births+=1
            else:
                alive.remove(e[2]);deaths+=1
                assert t-birthtime[e[2]]==e[3]
                lifespan.append(e[3])
        n=len(alive)
        if n<popmin:popmin=n;mins=t
        full+=int(n==12000)
        popmax=max(n,popmax)
        changes.append([t,n])
        if t%100:continue
        r=rec[t//100]
        assert (r['t'],r['births'],r['deaths'])==(t,births,deaths)
        if hi:assert atime==r['agent_time'] and n==r['pop']
        x=np.load(folder/f's{t:05}.npy')
        ids=x[:,0].astype(int);p=x[:,4].astype(int);a=x[x[:,2]>0]
        assert len(ids)==len(set(p))==n and alive==set(ids) and n==10000+births-deaths
        g=line[ids];counts=np.bincount(g,minlength=10001)
        grid=np.full(384*384,-1);grid[p]=np.arange(n)
        near=np.stack([grid[p//384*384+(p%384+1)%384],grid[(p+384)%(384**2)]])
        _,u=np.where(near>=0);v=near[near>=0]
        pairs=set((np.minimum(ids[u],ids[v])*10000000+np.maximum(ids[u],ids[v])).tolist())
        rmean=rain(np.arange(384**2),t).mean()
        wet=rain(p,t)
        field=exitgap=move=entry=disp=corr=0.
        matched=0;repeatable=0
        if prev is not None and n:
            oldid,op,ow,ot=prev
            shared,i,j=np.intersect1d(oldid,ids,return_indices=True,assume_unique=True)
            matched=len(shared)
            if matched:
                newrain=rain(op,t)
                field=avg(newrain)-avg(ow)
                exitgap=avg(newrain[i])-avg(newrain)
                move=avg(wet[j]-newrain[i])
                entry=avg(wet)-avg(wet[j])
                assert abs(field+exitgap+move+entry-avg(wet)+avg(ow))<1e-6
                dx=np.abs(op[i]%384-p[j]%384);dy=np.abs(op[i]//384-p[j]//384)
                disp=avg(np.hypot(np.minimum(dx,384-dx),np.minimum(dy,384-dy)))
                repeatable=int((op[i]==p[j]).sum())
        prev=ids,p,wet,t
        hist=dict(group=label,t=t,pop=n,births=births,deaths=deaths,time=atime,founders=int((ids<=10000).sum()),
          age=avg(x[:,2]),maxgen=int(x[:,3].max()) if n else 0,avggen=avg(x[:,3]),clans=int((counts>0).sum()),
          top=counts.max(),topID=counts.argmax(),top10=np.sort(counts)[-10:].sum(),neff=ratio(n*n,counts@counts),
          plant=r['plant'],marks=r['marks'],energy=avg(x[:,5]),water=avg(x[:,6]),health=avg(x[:,7]),
          energy_low=avg(x[:,5]<.1),water_low=avg(x[:,6]<.1),localPlant=avg(x[:,8]),localMoist=avg(x[:,9]),
          eat=avg(a[:,17]),drink=avg(a[:,18]),voice=avg(a[:,19]),chemical=avg(a[:,20]),birthDrive=avg(a[:,21 if hi else 23]),
          velocity=avg(np.linalg.norm(a[:,14:16],axis=1)),turn=avg(np.abs(a[:,16])),contact=avg(a[:,13]),holding=avg(x[:,12]>0),
          joins=r['joins'],harvest=r['harvest'],wear=r['wear'],effort=r['work' if hi else 'effort'],
          transfers=r['transfers' if hi else 'repick'],neighbors=len(pairs),oldPairs=len(pairs&edges),same=int((g[u]==g[v]).sum()),
          expected=ratio(counts@(counts-1),n*(n-1)),rain=avg(wet),rainAll=rmean,wetter=avg(wet)-rmean,
          field=field,exit=exitgap,move=move,entry=entry,shared=matched,disp=disp,returnCount=repeatable,
          deathsInterval=len(lifespan),medianDeath=float(np.median(lifespan)) if lifespan else None)
        edges=pairs
        stats.append(hist)
        atime=0;lifespan=[]
    print(label,'population min/step',popmin,mins,'full',full,'median death',np.median(endtimes))
    print('last',[(k,round(float(stats[-1][k]),4)) for k in ['t','pop','births','deaths','clans','maxgen','avggen','topID','top','neff','plant','eat','drink','birthDrive','wetter']])
    return stats,changes,counts,dict(min=popmin,min_t=mins,full=full,median=float(np.median(endtimes)),peak=popmax)
def main():
    last=min(list(lines(high/'history.jsonl'))[-1]['t'],max(int(f.stem[1:]) for f in high.glob('s?????.npy')))
    cfg=next(lines(low/'settings.jsonl'));new=next(lines(high/'settings.jsonl'))
    assert all(v==new[k] for k,v in cfg.items())
    a=np.load(high/'s00000.npy');b=np.load(low/'s00000.npy')
    assert np.array_equal(a[:,list(range(9))+list(range(10,21))],b[:,list(range(9))+list(range(10,21))])
    l,tl,lc,info1=compare(low,'baseline',last)
    h,th,hc,info2=compare(high,'stress',last)
    save('comparison.csv',l+h)
    save('population.csv',[dict(t=i,baseline=x[1],stress=y[1]) for i,(x,y) in enumerate(zip(tl,th))])
    save('lineages.csv',[dict(founder=i,baseline=lc[i],stress=hc[i]) for i in range(1,10001)])
    (root/'check.json').write_text(json.dumps(dict(through=last,baseline=info1,stress=info2,shared=int(((lc>0)&(hc>0)).sum())),indent=2))
    for rows in [l,h]:
        tail=[r for r in rows if r['shared']]
        print('interval means',[(key,round(avg([r[key] for r in tail]),5)) for key in ['field','exit','move','entry','wetter','disp']])
if __name__=='__main__':main()

