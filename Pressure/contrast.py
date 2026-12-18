"""Fork a single physical and neural checkpoint. No supervised targets or policy edits."""
from argparse import ArgumentParser
import json, pathlib
import torch as T
from engine import World,configure
from observe import Observer
def trial(path,branch,steps,folder,uid):
    w=World.load(path)
    if branch=='isolate':w.isolate_one(uid)
    elif branch=='blocked':w.c.block=True
    elif branch=='shuffled':w.c.shuffle=True
    elif branch=='climate':w.c.climate+=.4
    elif branch=='erase':w.mark.zero_()
    elif branch=='appearance':
        sel=w.i[w.alive]
        w.skin[sel]=w.skin[sel.roll(1)]
    elif branch=='no-composite':
        # Physical counterfactual: sever load transmission through existing joints.
        w.obj[:,15]=0;w.hand[:,:,15]=0
    elif branch!='control':w.c.disabled=list(set(w.c.disabled+branch.split('+')))
    configure(w)
    o=Observer(folder/branch)
    o.log('settings',dict(branch=branch,source=str(path),start=w.t,uid=uid))
    o.sample(w)
    ids=w.uid[w.alive].clone()
    pos=w.pos.clone()
    start=w.t
    energy=float(w.body[w.alive].mean())
    h=w.zeros(4)
    for _ in range(steps):
        if not w.alive.any():break
        w.step()
        o.record(w)
        h+=T.stack([w.harvest.sum(),w.work.sum(),w.joined.sum(),w.wear.sum()])
    if o.history[-1]['t']!=w.t:o.sample(w)
    alive=w.alive
    count=int(alive.sum())
    return dict(branch=branch,start=start,end=w.t,cohort=len(ids),population=count,
        retained=int(T.isin(w.uid[alive],ids).sum()),energy0=energy,
        energy1=float(w.body[alive].mean()) if count else None,
        displaced=int(((w.pos!=pos)&alive&T.isin(w.uid,ids)).sum()),
        **dict(zip(['harvest','work','joins','wear'],h.tolist())))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('checkpoint',type=pathlib.Path)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--uid',type=int,default=0)
    p.add_argument('--out',type=pathlib.Path,required=True)
    p.add_argument('--branches',nargs='+',default=['control','blocked','shuffled','climate','arms','vision',
        'vision+ears','ears','paint','erase','appearance','no-composite','isolate'])
    args=p.parse_args()
    w=World.load(args.checkpoint)
    uid=args.uid or int(w.uid[w.alive][0])
    del w
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'summary.jsonl').open('w') as f:
        for b in args.branches:
            if not b.replace('-','').replace('+','').isalpha():p.error('Invalid branch')
            r=trial(args.checkpoint,b,args.steps,args.out,uid)
            print(json.dumps(r),flush=True);f.write(json.dumps(r)+'\n')

