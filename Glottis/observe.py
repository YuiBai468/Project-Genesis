"""Read-only population statistics. Never calls policy, mutates world or consumes its RNG."""
import base64,io,math,json
from collections import deque,Counter
import numpy as np
import torch as T
from PIL import Image

def png(rgb):
    buf=io.BytesIO()
    Image.fromarray((rgb.clamp(0,1)*255).byte().cpu().numpy()).save(buf,'PNG',compress_level=1)
    return base64.b64encode(buf.getvalue()).decode()

def entropy(x):
    if len(x)==0:return 0.
    p=np.unique(x,return_counts=True)[1]/len(x)
    return float(-(p*np.log2(p)).sum())

def mi(x,y):
    return max(0.,entropy(x)+entropy(y)-entropy(x.astype('int64')*65536+y))

def raster(w,layer='world'):
    if layer=='world':v=w.rgb()
    else:
        v=dict(plant=w.plant,water=w.wet,trace=w.mark[:,3],change=w.change.log1p()/3,
               chemical=w.chem.mean(1),sound=w.sound.mean(1),loose=w.loose)[layer].clamp(0,1)
        v=T.stack([v**2,.05+.86*v,.14+.56*v.sqrt()],1)
    return png(v.view(w.s,w.s,3))

def extract(w,uid):
    idx=w.i[(w.uid==uid)&w.alive]
    if not len(idx):return None
    i=int(idx[0])
    x=w.x[i]
    return dict(uid=uid,pos=int(w.pos[i]),age=int(w.age[i]),gen=int(w.gen[i]),
        parent=int(w.parent[i]),mate=int(w.mate[i]),morph=int(w.morph[i]),
        camera=png(x[:3072].view(32,32,3)),senses=x[3072:].tolist(),
        gate=[float(w.gate[i]),float(w.gate_mu[i]),float(w.voice_cost[i])] if hasattr(w,'gate') and w.age[i]>0 else None,
        actions=w.a[i].tolist(),features=w.features[i].tolist(),memory=w.hidden[i].tolist(),
        body=[float(v[i]) for v in [w.body,w.water,w.hp]],hands=w.hand[i].tolist(),
        drift=float((w.head[i].flatten()-w.genome[i,-5635:]).norm()))

class Observer:
    def __init__(self,folder):
        self.path=folder
        self.history=deque(maxlen=360)
        self.edges=Counter()
        self.follows=Counter()
        self.pedigree={}
        self.previous={}
        self.signatures={}
        self.recent=deque(maxlen=24)
        self.totals=None
        self.groups={}
        self.link=[]
        self.path.mkdir(parents=True,exist_ok=True)

    def log(self,name,entry):
        with (self.path/(name+'.jsonl')).open('a',encoding='utf8') as f:
            f.write(json.dumps(entry,ensure_ascii=False,separators=(',',':'))+'\n')

    def record(self,w):
        # Full event stream; per-step accumulated physical outcomes
        if w.events:
            for event in w.events:
                if event[0]=='birth':self.pedigree[event[2]]=event[3:]
            with (self.path/'events.jsonl').open('a') as f:
                f.writelines(json.dumps(e)+'\n' for e in w.events)
            w.events.clear()
        row=T.stack([w.harvest.sum(),w.work.sum(),w.wear.sum(),w.joined.sum(),
                     (w.transfers>0).sum(),w.moves.sum(),w.reward.sum()])
        self.totals=row if self.totals is None else self.totals+row
        if w.t%w.c.sample==0:self.sample(w)

    def sample(self,w):
        idx=w.i[w.alive]
        n=len(idx)
        totals=self.totals.tolist() if self.totals is not None else [0]*7
        self.totals=None
        stat=dict(t=w.t,n=n,births=w.births,deaths=w.deaths,plant=float(w.plant.mean()),
                  marks=float(w.mark[:,3].mean()),age=0,gen=0,entropy=0,signalMI=0,
                  receiveMI=0,neighbor=0,drift=0,uniqueCells=0,kinSimilarity=None,
                  **dict(zip(['harvest','effort','wear','joins','repick','moves','reward'],totals)))
        if n:
            p=w.pos[idx]
            a=w.a[idx]
            uid=w.uid[idx]
            voice=a[:,25:89].relu()
            code=((voice[:,:6]>.24)*(2**T.arange(6,device=w.d))).sum(1)
            behavior=((a[:,[0,1,6,14,21,23,26,110]]>.18)*(2**T.arange(8,device=w.d))).sum(1)
            sound=w.x[idx,3072:3200].mean(1)
            rows=T.stack([uid,p,w.parent[idx],w.morph[idx],code,behavior,
                         (w.plant[p]*4).long(),(sound*16).long(),w.heading[idx],
                         w.age[idx],w.body[idx],w.harvest[idx],w.hand[idx,:,0].sum(1),
                         w.mark[p,3],a[:,3:19].abs().mean(1),voice.mean(1),
                         w.x[idx,:3072].mean(1),w.x[idx,3200:3264].mean(1)],1).double().cpu().numpy()
            # Preserve integer identity even beyond FP32 mantissa range
            ids=uid.tolist();parents=w.parent[idx].tolist()
            code,behavior,env=rows[:,4:7].astype(int).T
            neighbors=w.occ[w.adj[p]]
            pairs=T.nonzero(neighbors>=0)
            links=T.stack([uid[pairs[:,0]],w.uid[neighbors[pairs[:,0],pairs[:,1]]]],1).tolist()
            current={u:(int(r[1]),float(r[8]),int(r[7]),int(r[5])) for u,r in zip(ids,rows)}
            self.edges=Counter({k:v*.95 for k,v in self.edges.items() if v>.3 and k[0] in current and k[1] in current})
            self.follows=Counter({k:v*.95 for k,v in self.follows.items() if v>.3 and tuple(sorted(k)) in self.edges})
            for u,v in links:
                if u<v:self.edges[u,v]+=1
                if u in self.previous and v in self.previous:
                    if current[v][0]!=self.previous[v][0] and math.cos((current[v][1]-self.previous[u][1])*math.pi/4)>.88:
                        self.follows[u,v]+=1
            self.link=[[u,v,round(count,2),round(self.follows[u,v],2),round(self.follows[v,u],2)]
                       for (u,v),count in self.edges.most_common(50)]
            xy=np.array([(self.previous[u][2],current[u][3]) for u in ids if u in self.previous],dtype=int)
            kin=[1-(current[u][3]^self.previous[v][3]).bit_count()/8 for u,v in zip(ids,parents) if v in self.previous]
            stat.update(age=float(rows[:,9].mean()),gen=int(w.gen[idx].max()),entropy=entropy(behavior),
                signalMI=mi(code,env),receiveMI=mi(*xy.T) if len(xy) else 0,
                neighbor=len(links)/n,drift=float((w.head[idx].flatten(1)-w.genome[idx,-5635:]).abs().mean()),
                uniqueCells=len(set(r[0] for r in current.values())-{r[0] for r in self.previous.values()}),
                kinSimilarity=float(np.mean(kin)) if kin else None)
            self.previous=current
            self.groups={int(b):rows[rows[:,3]==b,9:].mean(0).tolist() for b in np.unique(rows[:,3])}
            self.log('relations',dict(t=w.t,links=self.link,profiles=self.groups))
            # Bounded panel of raw observation data for offline analysis
            # Longitudinal action specialization and revisits among surviving panel IDs.
            profiles={u:r[[11,12,14,15]] for u,r in zip(ids,rows)}
            self.recent.append(profiles)
            if len(self.recent)>=3:
                stable=set.intersection(*(set(frame) for frame in self.recent))
                if len(stable)>1:
                    z=np.array([[frame[u] for u in sorted(stable)] for frame in self.recent])
                    stat['specialization']=(z.mean(0).var(0)/(z.var((0,1))+1e-9)).tolist()
            used=w.hand[idx,:,18].amax(1)>0
            stat['holdingComposite']=int(used.sum())
            stat['holdingHarvest']=float(w.harvest[idx][used].sum())
            stat['surfaceContact']=float(rows[:,13].mean())
            stat['voiceEntropy']=entropy(code)
            stat['jointSensoryMI']=mi((rows[:,16]>.09).astype(int)*2+(rows[:,17]>.01),behavior)
            if w.c.panel<=0:return self.finish(stat)
            selection=idx[:w.c.panel]
            self.log('panel',dict(t=w.t,ids=ids[:w.c.panel],rows=rows[:w.c.panel].tolist(),hands=w.hand[selection].tolist(),
                    actions=w.a[selection].tolist(),senses=w.x[selection,3072:].tolist()))
        return self.finish(stat)

    def finish(self,stat):
        self.history.append(stat)
        self.log('metrics',stat)
        return stat

    def tree(self,w,uid):
        result=[]
        todo=[uid]
        seen=set()
        while todo and len(result)<40:
            u=todo.pop(0)
            if not u or u in seen:continue
            seen.add(u)
            rec=self.pedigree.get(u)
            if rec is None:
                hit=w.i[w.uid==u]
                if len(hit):
                    i=int(hit[0]);rec=[int(w.parent[i]),int(w.mate[i]),int(w.gen[i])]
            if rec:
                result.append([u,*rec]);todo+=rec[:2]
        return result

