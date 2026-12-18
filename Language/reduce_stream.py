"""One sequential pass over the large archive. Requires only NumPy and the recorded files."""
from pathlib import Path
import numpy as np,json,time,sys
here=Path(__file__).resolve().parent;d=here/'observed';arc=d/'streams'
out=here/'derived';out.mkdir(exist_ok=True)
wait='--follow' in sys.argv
def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}
def save(path,**kw):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,**kw)
    tmp.replace(path)
prev=[]
for k in range(12000,24000,50):
    p=arc/f'frame{k:05}.npz'
    while not p.exists() and wait and not (d/'state.pt').exists():time.sleep(3)
    if not p.exists():break
    f=load(p);x=f['data'];ptr=f['ptr']
    assert (np.diff(ptr)>0).all() and ptr[-1]==len(x) and len(f['t'])==50
    assert (f['t']==np.arange(k,k+50)).all()
    t=np.repeat(f['t'],np.diff(ptr)).astype('i4')
    # Derive statistics at each decision. Select full histories by UID, not by longevity.
    amp=x['voice'].sum(1,dtype=np.int32)/255
    peak=x['voice'].argmax(1)
    active=(x['voice']>=51).sum(1)
    sample=x['uid']%29==7
    sample_idx=np.where(sample)[0]
    ear=x['ears'][sample_idx].astype('f4')
    hearing=ear.reshape(-1,2,64).mean(2)
    save(out/f'p{k}.npz',t=t[sample_idx],uid=x['uid'][sample_idx],age=x['age'][sample_idx],
        ctx=x['ctx'][sample_idx],v=x['voice'][sample_idx],intent=x['mu'][sample_idx],chem=x['emitChem'][sample_idx],
        hearing=hearing,cell=x['cell'][sample_idx],gen=x['gen'][sample_idx])
    def total(v):return np.add.reduceat(v,ptr[:-1])
    stats=dict(t=f['t'],n=np.diff(ptr),amp=total(amp),silent=total(amp==0),maxgen=np.maximum.reduceat(x['gen'],ptr[:-1]),
        active=total(active),sumv=total(x['voice'].astype(np.int32)),sumchem=total(x['emitChem'].astype(np.int32)),
        env=total(x['ctx'][:,[1,2,4,5,7,9]].astype('f4')))
    # Only a frame tail is needed to match origins at chunk boundaries.
    def small(rows):
        return dict(uid=rows['uid'].copy(),v=rows['voice'].copy(),ctx=rows['ctx'].copy(),cell=rows['cell'].copy(),
           mu=rows['mu'].copy(),chem=rows['emitChem'].copy())
    cf=arc/f'pair{k}.npz'
    for retry in range(20):
        if cf.exists():break
        time.sleep(.15)
    if cf.exists():
        pairs=load(cf)
        def by_uid(s,uid):
            if s<k:row=prev[s-k]
            else:row=small(x[ptr[s-k]:ptr[s-k+1]])
            order=np.argsort(row['uid'])
            idx=order[np.searchsorted(row['uid'][order],uid).clip(0,len(order)-1)]
            good=row['uid'][idx]==uid
            res={key:val[idx] for key,val in row.items()}
            res['ok']=good
            return res
        acc=[]
        for step in np.unique(pairs['t']):
            ix=pairs['t']==step
            who=pairs['who'][ix];recv=who[:,0];send=who[:,1]
            assert np.all(recv!=send)
            r=by_uid(step,recv)
            assert r['ok'].all() and (r['cell']==who[:,2]).all()
            hist=[by_uid(step-lag,send) for lag in range(1,5)]
            h=hist[0]
            assert h['ok'].all() and np.all(h['cell']==who[:,3])
            v=pairs['voice'][ix]
            assert abs(h['v'].astype('f4')/255-v).max()<.0021
            act=pairs['act'][ix]
            assert abs(r['v'].astype('f4')/255-act[:,0,25:89].clip(0)).max()<.0021
            assert abs(pairs['donor'][ix].astype('f4').sum(1)-v.sum(1)).max()<.02
            assert np.isfinite(act).all()
            moves=np.take(act,[0,1,2,21,23,113],axis=2)
            moves[:,:,3:5]=moves[:,:,3:5].clip(0)
            calls=act[:,:,25:89].clip(0)
            diff=calls[:,1:]-calls[:,:1]
            actions=moves[:,1:]-moves[:,:1]
            save_fields=dict(t=pairs['t'][ix],who=who,ctx=pairs['ctx'][ix],v=v.astype('f2'),old=np.stack([q['v'] for q in hist[1:]],1),
                valid=np.logical_and.reduce([q['ok'] for q in hist]),send_mu=h['mu'],send_chem=h['chem'],
                sender=h['ctx'],receiver=r['ctx'],ear=pairs['ear'][ix].astype('f4').mean(2),
                acts=moves,answer=r['v'],answer_mu=r['mu'],other=pairs['donor'][ix],
                vocal_mae=np.abs(diff).mean(2),vocal_sum=diff.mean(2),
                motor_mae=np.abs(actions).mean(2),motor_l2=np.linalg.norm(actions,axis=2),
                change_peak=(calls[:,1:].argmax(2)!=calls[:,:1].argmax(2)),
                call_bias=diff[:,2].astype('f2'))
            acc.append(save_fields)
        save(out/f'q{k}.npz',**{key:np.concatenate([r[key] for r in acc]) for key in acc[0]})
    prev=[small(x[ptr[i]:ptr[i+1]]) for i in range(-5,-1)]
    save(out/f'm{k}.npz',**stats)
    if k%500==0:print(k,len(x),len(sample_idx),flush=True)
    del x,f


