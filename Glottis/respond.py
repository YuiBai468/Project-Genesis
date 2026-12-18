"""Direct sender effect. Condition on previous vocal activity; never assign intent."""
from turns import *
from scipy.special import ndtr
from summarize import write
# Sequential lineage reconstruction and frame accounting
def run():
    families=np.arange(3000000,dtype=np.int32)
    alive=set(range(1,10001));births=deaths=0
    familyrows=[];rows=[];hist=[]
    with (obs/'events.jsonl').open() as fh:
        e=json.loads(next(fh))
        for t in range(0,24000,100):
            f=data/f'frame{t:05}.npz'
            while not (data/f'frame{t+100:05}.npz').exists() and not (obs/'state.pt').exists():
                if 'watch' not in sys.argv:return
                time.sleep(20)
            if not f.exists():break
            with np.load(f) as d:
                a=d['data'];ptr=d['ptr']
            seq=[a[i:j] for i,j in zip(ptr,ptr[1:])]
            for j,r in enumerate(seq):
                assert len(alive)==len(r)
                if j==0:assert alive==set(r['uid'])
                while e and e[1]==t+j+1:
                    if e[0]=='birth':
                        assert e[3] in alive and e[4]==0
                        alive.add(e[2]);families[e[2]]=families[e[3]];births+=1
                    else:alive.remove(e[2]);deaths+=1
                    line=next(fh,None);e=json.loads(line) if line else None
            if not e and t!=23900 and len(alive):raise RuntimeError('event list finished early')
            fam=families[a['uid']];count=np.bincount(fam,minlength=10001)
            closed=np.bincount(fam,a['power']==0,minlength=10001)
            for i in np.argsort(-count)[:6]:
                if count[i]:familyrows.append(dict(t=t,uid=i,n=count[i],share=count[i]/len(a),closed=closed[i]/count[i]))
            hist.append(dict(t=t+100,n=len(alive),births=births,deaths=deaths,founders=len(np.unique(families[list(alive)]))))
            pair=data/f'pair{t:05}.npz'
            if pair.exists():
                with np.load(pair) as d:
                    ts=d['t'];who=d['who'];g=d['gates'];power=d['voice'].mean(1)
                decision=ndtr(g[:,:,0].astype(float)/.1)
                diff=decision[:,0]-decision[:,1]
                eligible=power>0
                assert (who[:,0]!=who[:,1]).all()
                # t multiples of 32 and frame blocks of 100 sometimes meet at a boundary
                prev=np.zeros(len(ts),bool);stop=prev.copy();both=prev.copy()
                for instant in np.unique(ts):
                    idx=ts==instant
                    j=instant-t
                    z,ok=lookup(seq[j-1] if j else tail,who[idx,:2])
                    assert ok.all() and np.allclose(z['power'][:,1],power[idx],atol=1.e-6)
                    prev[idx]=z['power'][:,0]>0
                    r,ok=lookup(seq[j],who[idx,:2])
                    assert ok[:,0].all() and np.array_equal(r['gate'][:,0],g[idx,0,1])
                    both[idx]=ok[:,1];stop[idx]=r['gate'][:,1]==0
                for label,mask in [('all',eligible),('ongoing',eligible&prev),('rest',eligible&~prev),
                                    ('handoff',eligible&~prev&both&stop),('overlap',eligible&~prev&both&~stop),
                                    ('strong',power>.02)]:
                    r=decision[mask]
                    rows.append(dict(t=t,subset=label,n=len(r),open=r[:,0].sum(),cut=r[:,1].sum(),shuffle=r[:,2].sum(),
                                      abs=np.abs(diff[mask]).sum(),actual=(g[mask,0,1]>0).sum(),removed=(g[mask,1,1]>0).sum()))
            tail=seq[-1].copy()
            if t%1000==900 or (obs/'state.pt').exists() and t==23900:
                write('response',rows);write('founders',familyrows);write('census',hist)
                print('audited',hist[-1],flush=True)
if __name__=='__main__':run()

