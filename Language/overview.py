from analysis_common import *
m=stack('m','t n amp silent active sumv sumchem maxgen'.split())
t0=m['t'][0];end=int(m['t'][-1]+1)
assert t0==12000 and np.array_equal(m['t'],np.arange(12000,end))
anchor=root.parent/'Pressure'/'stress'
prior=list(readlines(anchor/'history.jsonl'))[-1]
log=[e for e in readlines(obs/'history.jsonl') if e['t']<=end]
assert prior['t']==t0 and m['n'][0]==prior['pop']==5282
live=set(np.load(anchor/'s12000.npy')[:,0].astype(int))
births=deaths=0
events=iter(readlines(obs/'events.jsonl'))
e=next(events,None)
for i,t in enumerate(m['t']):
    assert len(live)==m['n'][i]
    while e and e[1]==t+1:
        if e[0]=='death':
            live.remove(e[2]);deaths+=1
        else:
            assert e[3] in live and e[2] not in live
            live.add(e[2]);births+=1
        e=next(events,None)
    if (t+1)%100==0:
        r=log[(t+1-12000)//100-1]
        assert r['n']==len(live) and r['deaths']==prior['deaths']+deaths and r['births']==prior['births']+births
def stat(l,h):
    sl=slice(l,h)
    n=int(m['n'][sl].sum())
    v=m['sumv'][sl].sum(0)/n/255
    return dict(start=int(l+12000),end=h+12000,observations=n,meanPop=n/(h-l),voice=float(v.mean()),
        top=int(v.argmax())+1,active=m['active'][sl].sum()/n,silent=int(m['silent'][sl].sum()),maxgen=m['maxgen'][sl].max())
s=stat(0,end-12000)
s.update(births=births,deaths=deaths,n=len(live),min=int(m['n'].min()),max=int(m['n'].max()),initial=prior['pop'],seconds=log[-1]['seconds'])
save('overview',s);print(s)
write('timeline',[stat(k,min(k+100,end-12000)) for k in range(0,end-12000,100)])
write('channels',[dict(channel=i+1,mean=avg) for i,avg in enumerate(m['sumv'].sum(0)/255/s['observations'])])
if end==24000:np.save(results/'final_ids.npy',np.array(sorted(live)))

