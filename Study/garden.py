"""Common garden. Run after the matching checkpoint exists, from the same Genesis installation."""
from pathlib import Path
import sys,json,copy,gc
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'Genesis'))
from engine import World,Config,T,configure
import physics
out=root/'data'
phase=int(sys.argv[1])
seeds=list(map(int,sys.argv[2:]))
ancestors={u:u for u in range(1,10001)}
for line in (out/'events.jsonl').open():
    if not line.endswith('\n'):break
    e=json.loads(line)
    if e[1]>phase:break
    if e[0]=='birth':ancestors[e[2]]=ancestors[e[3]]
N=512
# Avoid constructing a DP4A copy of full parent population during sampling.
p=T.load(root/f'state{phase}.pt',weights_only=True)
data=p['state']
assert data['t']==phase
live=T.where(data['alive'])[0].cpu().numpy()
sets={}
for seed in seeds:
    rng=np.random.default_rng(seed)
    slots=rng.choice(live,N,replace=False)
    uid=data['uid'][slots].tolist()
    founder=np.array([ancestors[i] for i in uid])
    random=rng.choice(10000,N,replace=False)+1
    perm=rng.permutation(3*N)
    sets[seed]=(data['genome'][slots].clone(),founder,random,perm,uid)
del data,p
gc.collect()
base=World(Config(n=10000,capacity=12000,side=384,backend='torch',seed=42))
for seed,(g,founder,random,perm,uid) in sets.items():
    all_g=T.cat([base.genome[random-1],base.genome[founder-1],g])[perm]
    sets[seed]=(all_g,perm,np.concatenate([random,founder,uid])[perm])
del base
T.cuda.empty_cache()
normal_contact=physics.contact
def sham(item,force,angle):
    _,wear,cost=normal_contact(item,force,angle)
    amount=normal_contact(item*0,force,angle)[0]
    return amount,wear,cost
def trial(seed,condition):
    genes,order,ids=sets[seed]
    w=World(Config(n=3*N,capacity=3*N,side=138,seed=seed,backend='q8',mode='hybrid',
                   disabled=['birth'],block=condition=='block',shuffle=condition=='shuffle'))
    w.genome.copy_(genes)
    w.head.copy_(genes[:,-5635:].reshape(-1,115,49))
    w.fast.refresh(w,w.i)
    physics.contact=sham if condition=='bare' else normal_contact
    counts=w.zeros(w.n,9)
    for _ in range(320):
        present=w.alive.clone()
        carrying=(w.hand[:,:,18]>0).any(1)
        w.step()
        counts+=T.stack([present,w.harvest,w.work,w.a[:,21].relu(),w.a[:,23].relu(),
                         w.joined,carrying,w.pressure*present,w.a[:,25:89].relu().mean(1)],1)
    assert not w.births
    row=T.cat([w.alive[:,None],counts,w.body[:,None],w.water[:,None]],1).cpu().numpy()
    groups=order//N
    np.savez_compressed(out/f'trial{phase}_{seed}_{condition}.npz',group=groups,order=order,ids=ids,raw=row)
    for i,name in enumerate(['random','ancestor','current']):
        r=row[groups==i]
        agent_time=r[:,1].sum()
        result=dict(step=phase,seed=seed,condition=condition,group=name,n=N,
            survivors=int(r[:,0].sum()),alive_steps=float(r[:,1].mean()),harvest=float(r[:,2].sum()/agent_time),
            work=float(r[:,3].sum()/agent_time),eat=float(r[:,4].sum()/agent_time),drink=float(r[:,5].sum()/agent_time),
            joins=int(r[:,6].sum()),holding=float(r[:,7].sum()/agent_time),
            pressure=float(r[:,8].sum()/agent_time),voice=float(r[:,9].sum()/agent_time))
        with (out/f'garden{phase}.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        print(phase,seed,condition,name,result['survivors'],round(result['alive_steps'],1),flush=True)
from contest import contest
for seed in seeds:
    if phase!=6000:
        for condition in ('control','block','shuffle','bare'):
            trial(seed,condition)
    if phase!=2400:
        physics.contact=normal_contact
        contest(seed,*sets[seed],out,phase)

