"""Extra assay with reproduction enabled. Receives groups from garden.py."""
from pathlib import Path
import numpy as np
from engine import World,Config,T
def contest(seed,genes,order,ids,d,phase):
    w=World(Config(n=1536,capacity=2304,side=138,seed=seed,backend='q8',mode='hybrid'))
    w.genome[:1536].copy_(genes)
    w.head[:1536].copy_(genes[:,-5635:].reshape(-1,115,49))
    w.fast.refresh(w,w.i[:1536])
    families={i+1:arm//512 for i,arm in enumerate(order)}
    first=np.zeros(3,int);total=first.copy();deaths=first.copy();leaves=first.copy()
    fertile=set()
    for _ in range(360):
        w.step()
        for e in w.events:
            u=e[2]
            if e[0]=='birth':
                par=e[3]
                families[u]=families[par]
                total[families[par]]+=1
                if par<=1536:
                    first[families[par]]+=1
                    fertile.add(par)
            else:deaths[families[u]]+=1
        w.events.clear()
    for i in w.uid[w.alive].tolist():leaves[families[i]]+=1
    assert np.array_equal(leaves,512+total-deaths)
    import json
    for i,name in enumerate(['random','ancestor','current']):
        result=dict(step=phase,seed=seed,group=name,initial=512,fertile=sum(int(families[u]==i) for u in fertile),direct=int(first[i]),total=int(total[i]),deaths=int(deaths[i]),remaining=int(leaves[i]))
        print('contest',result,flush=True)
        with (d/f'contest{phase}.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')

