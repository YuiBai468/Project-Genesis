from turns import *
# Compare intact k-grams at equal vs distinct start times, no cyclic joins.
def test(a,b):
    def counts(u,v):
        actual=np.count_nonzero(u&v)
        total=(u.sum(1)*v.sum(1)).sum()
        return np.array([actual,(int(total)-actual)/(u.shape[1]-1)])
    def pat(x,s):
        return np.logical_and.reduce([x[:,i:i+11-len(s)]==int(v) for i,v in enumerate(s)])
    def both(s,r):
        return counts(pat(a,s),pat(b,r))+counts(pat(b,s),pat(a,r))
    return np.stack([counts(a,b),both('10','01'),both('101','010'),both('100','001')])
def stats(t):
    with np.load(data/f'frame{t:05}.npz') as d:
        a=d['data'];ptr=d['ptr']
    seq=[a[i:j] for i,j in zip(ptr,ptr[1:])]
    ids,val,ts=map(np.concatenate,zip(*(windows(seq[j:j+10],t+j) for j in range(0,100,10))))
    z={'t':t,'windows':len(ids)}
    for pref,cut in [('',0),('loud',.02),('soft',.001)]:
        x,y=(val>cut).transpose(1,0,2)
        for name,(v,b) in zip(['overlap','ab','aba','gap'],test(x,y)):
            z[pref+name]=v;z[pref+name+'Base']=b
    # Long closed stretches and within-life changes at same hidden states, equal weighting by UID.
    if len(ids):
        eligible=(val>0).any(2).all(1)&(val==0).any(2).all(1)
        z['bothSwitch']=int(eligible.sum())
    else:z['bothSwitch']=0
    ids,inv=np.unique(a['uid'],return_inverse=True)
    count=np.bincount(inv);silent=np.bincount(inv,a['power']==0)
    z['full100']=int((count==100).sum());z['quiet100']=int((silent==100).sum())
    z['talk100']=int(((count==100)&(silent==0)).sum())
    z['birthGate']=int(((a['age']==0)&(a['gene']<=0)).sum())
    z['birthN']=int((a['age']==0).sum())
    z['sameThreshold']=int((a['power']<.5/255/64).sum())
    return z
if __name__=='__main__':
    folder=root/'intact';folder.mkdir(exist_ok=True)
    for t in range(0,24000,100):
        dest=folder/f'{t:05}.json'
        if dest.exists():continue
        while not (data/f'frame{t:05}.npz').exists():
            if (obs/'state.pt').exists() or 'watch' not in sys.argv:sys.exit()
            time.sleep(15)
        z=stats(t)
        dest.write_text(json.dumps(z))

