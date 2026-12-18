"""Read-only acoustic instrumentation for the high-pressure Genesis checkpoint."""
from pathlib import Path
import numpy as np
import torch as T
import json,os
# Compact loss for positive emissions only. Ears, odor, intended output and state are FP16.
FIELDS=['heading','energy','water','health','food','moist','loose','temp','pressure','density',
        'forward','side','turn','eat','drink','reproduce','reachL','reachR','mark','erase']
DT=np.dtype([('uid','i4'),('parent','i4'),('cell','i4'),('age','i2'),('gen','i2'),
             ('ctx','f2',len(FIELDS)),('voice','u1',64),('ears','f2',128),
             ('emitChem','u1',16),('smell','f2',64),('mu','f2',64)])
def atomic_npz(path,**kw):
    with open(str(path)+'.tmp','wb') as f:np.savez(f,**kw)
    os.replace(str(path)+'.tmp',path)
def clip(x):
    return x.relu().clamp_max(1).mul(255).round().byte()
class Listener:
    def __init__(self,folder,every=32,chunk=50):
        self.folder=Path(folder)
        self.folder.mkdir(parents=True,exist_ok=False)
        self.every=every;self.chunk=chunk
        self.frames=[];self.prev=None
        self.pairs=[]
    def frame(self,w):
        ids=w.i[w.alive];p=w.pos[ids]
        a=w.a[ids]
        z=T.stack([w.heading[ids],w.body[ids],w.water[ids],w.hp[ids],w.plant[p],
        w.moist[p],w.loose[p],w.temp[p],w.pressure[ids],(w.occ[w.adj[p]]>=0).sum(1),
        a[:,0],a[:,1],a[:,2],a[:,21].relu(),a[:,23].relu(),a[:,113],a[:,6],a[:,14],a[:,110].relu(),a[:,111].relu()],1)
        intended=T.atanh(a[:,25:89].clamp(-.999999,.999999))-w.c.noise*w.eps[ids,25:89]
        half=T.cat([z,w.x[ids,3072:3264],intended],1).half().cpu().numpy()
        code=clip(a[:,25:105]).cpu().numpy()
        meta=T.stack([w.uid[ids],w.parent[ids],p,w.age[ids],w.gen[ids]],1).int().cpu().numpy()
        r=np.empty(len(ids),dtype=DT)
        for j,k in enumerate(['uid','parent','cell','age','gen']):r[k]=meta[:,j]
        r['ctx']=half[:,:20];r['ears']=half[:,20:148];r['smell']=half[:,148:212];r['mu']=half[:,212:]
        r['voice']=code[:,:64];r['emitChem']=code[:,64:]
        self.frames.append((w.t,r))
    def save_source(self,w):
        # References where objects are replaced; explicit copies for tensors edited on death/birth.
        self.prev=(w.occ,w.heading.clone(),w.wall,w.a[:,25:89].relu(),w.uid.clone(),w.pos.clone(),w.body.clone(),w.water.clone(),
                   w.plant[w.pos],w.moist[w.pos],w.age.clone())
    def routes(self,w):
        occ,head,wall,voice,uid,pos,body,water,plant,moist,age=self.prev
        ears=w.near(w.pos[:,None],w.heading.round().long()[:,None]+T.tensor([6,2],device=w.d))
        adj=w.adj[ears]
        src=occ[adj]
        gain=.56+.4*((head[src.clamp_min(0)].round().long()-2*T.arange(4,device=w.d)-4)*T.pi/4).cos()
        src=T.cat([src,occ[ears][:,:,None]],2)
        gain=T.cat([gain,T.full_like(gain[:,:,:1],.15)],2)
        valid=(src>=0)&(uid[src.clamp_min(0)]!=w.uid[:,None,None])&~wall[ears][:,:,None]
        gain=gain*valid
        best=gain.flatten(1).argmax(1)
        who=src.flatten(1).gather(1,best[:,None]).squeeze(1)
        g=(gain*(src==who[:,None,None])).sum(2)
        heard=w.x[:,3072:3200].view(-1,2,64)
        slots=w.i[w.alive&(w.age>0)&(g.amax(1)>.1)&(heard.amax((1,2))<1.999)]
        return slots,who[slots],g[slots]
    def decision(self,w):
        """Only the final, unmodified forward pass supplies the world action."""
        if not self.prev or w.t%self.every:
            w.think();return
        idx,send,g=self.routes(w)
        if len(idx)<2:w.think();return
        occ,head,wall,voice,uid,pos,body,water,plant,moist,age=self.prev
        rng=w.rng.get_state();hidden=w.hidden
        ear=w.x[:,3072:3200].view(-1,2,64)
        heard=ear[idx].clone()
        v=voice[send];power=v.sum(1,keepdim=True)
        rand=T.Generator(device=w.d).manual_seed(2821+w.t)
        perm=T.randperm(64,device=w.d,generator=rand)
        # Swap with another live voice, rescaling to original total intensity.
        other=(occ[occ>=0])
        shift=int(w.t//self.every)%max(len(other)-1,1)+1
        peer=T.empty_like(w.i);peer[other]=other.roll(shift)
        donor=voice[peer[send]]
        swapped=donor*(power/donor.sum(1,keepdim=True).clamp_min(.0001))
        cut=heard-g[:,:,None]*v[:,None,:]
        results=[]
        for repl in (T.zeros_like(v),v[:,perm],swapped):
            ear[idx]=(cut+g[:,:,None]*repl[:,None,:]).clamp(-2,2)
            w.think()
            results.append(w.a[idx].clone())
            w.rng.set_state(rng);w.hidden=hidden
        ear[idx]=heard
        w.think()
        base=w.a[idx]
        response=T.stack([base]+results,1)
        routes=T.stack([w.uid[idx],uid[send],w.pos[idx],pos[send],w.age[idx],age[send],uid[peer[send]]],1)
        context=T.stack([body[send],water[send],plant[send],moist[send],w.body[idx],w.water[idx],
                       w.plant[w.pos[idx]],w.moist[w.pos[idx]],g[:,0],g[:,1]],1)
        self.pairs.append(dict(t=np.full(len(idx),w.t,dtype='i4'),who=routes.int().cpu().numpy(),
            ctx=context.cpu().numpy(),voice=v.cpu().numpy(),ear=heard.half().cpu().numpy(),
            donor=swapped.half().cpu().numpy(),permutation=perm.byte().cpu().numpy()[None,:].repeat(len(idx),0),
            act=response.cpu().numpy()))
    def flush(self):
        if not self.frames:return
        t0=self.frames[0][0]
        atomic_npz(self.folder/f'frame{t0:05}.npz',t=np.array([t for t,_ in self.frames]),
            ptr=np.cumsum([0]+[len(x) for _,x in self.frames]),data=np.concatenate([r for _,r in self.frames]))
        if self.pairs:
            atomic_npz(self.folder/f'pair{t0:05}.npz',**{k:np.concatenate([p[k] for p in self.pairs]) for k in self.pairs[0]})
        self.frames.clear();self.pairs.clear()
    @T.no_grad()
    def step(self,w):
        assert w.c.decision==1 and w.c.periods.get('ears',1)==1 and not any([w.c.block,w.c.shuffle,w.c.disabled,w.c.extras])
        w.ecology();w.deciding=True;w.sense()
        self.decision(w)
        self.frame(w)
        if (w.t+1)%self.every==0:self.save_source(w)
        else:self.prev=None
        w.transmit()
        dead=w.act()
        w.learn(dead)
        w.replace(dead)
        w.wall=w.rock|(w.obj[:,0]>.96)
        w.t+=1
        if len(self.frames)>=self.chunk:self.flush()

