"""Genesis | tensor world. All positions are flattened toroidal grid addresses."""
from dataclasses import dataclass, asdict, field
from body import configure, spans, SENSE
import math, os, extensions, pascal
import torch as T

@dataclass
class Config:
    n:int=512
    capacity:int=768
    side:int=96
    device:str='cuda:0'
    seed:int=42
    mode:str='hybrid'
    survival:float=.01
    death:float=-100.
    mutation:float=.012
    sigma:float=.025
    crossover:bool=False
    lr:float=.0004
    gate_noise:float=.10
    voice_noise:float=.12
    noise:float=.36
    lifespan:int=2400
    day:int=320
    growth:float=.014
    climate:float=0.
    block:bool=False
    shuffle:bool=False
    isolate:int=-1
    sample:int=25
    profiles:list=field(default_factory=list)
    disabled:list=field(default_factory=list)
    periods:dict=field(default_factory=dict)
    backend:str='torch'
    decision:int=1
    panel:int=64
    pressure_level:float=0.
    season:int=1600
    extras:list=field(default_factory=list)

SHAPES=[(8,49),(88,801),(144,137),(115,49)]
P=sum(a*b for a,b in SHAPES)

from senses import Sensors
from physics import Physics
class World(Sensors, Physics):
    def __init__(self,c,empty=False):
        assert 0<c.n<=c.capacity<=c.side**2*.6 and c.side>=32
        assert c.mode in ('evo','rl','hybrid') and min(c.day,c.sample,c.lifespan,c.decision)>0
        assert c.noise>0 and 0<=c.mutation<=1 and c.survival>=0 and c.death<=0
        self.c=c
        self.d=d=c.device
        self.rng=T.Generator(device=d).manual_seed(c.seed)
        self.t=0
        self.seq=c.n
        self.births=self.deaths=0
        self.events=[]
        self.s=s=c.side
        self.m=m=s*s
        self.n=n=c.capacity
        self.i=T.arange(n,device=d)
        self.cells=T.arange(m,device=d)
        self.dir=T.tensor([[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]],device=d)
        self.adj=self.offset(self.cells[:,None],self.dir[::2])
        # Perspective fan, nearest row first
        angle=(T.arange(8,device=d)[:,None,None]*math.pi/4+
               T.linspace(-.94,.94,32,device=d))
        r=T.arange(1,33,device=d)[:,None]
        self.rays=T.stack([(angle.cos()*r).round(),(angle.sin()*r).round()],-1).long()
        if empty:return
        self.alive=self.i<c.n
        self.uid=(self.i+1)*self.alive
        self.gen=self.i*0
        self.parent=self.i*0
        self.mate=self.i*0
        self.age=self.i*0
        self.heading=self.rand(n)*8
        self.phase=self.rand(n)
        self.pos=T.randperm(m,device=d,generator=self.rng)[:n].clone()
        self.body=self.rand(n)*.24+.64
        self.water=self.rand(n)*.25+.7
        self.hp=self.body*0+1
        self.pressure=self.body*0
        self.hidden=self.zeros(n,48)
        self.trace=self.zeros(n,114,49)
        self.genome=self.fresh(n)
        self.head=self.genome[:,-5635:].reshape(n,115,49).clone()
        self.value=self.zeros(n)
        self.acc=self.zeros(n)
        self.reward=self.zeros(n)
        self.harvest=self.zeros(n)
        self.x=self.zeros(n,3360)
        self.a=self.zeros(n,114)
        self.features=self.zeros(n,88)
        self.hand=self.zeros(n,2,22)
        self.joints=self.zeros(n,2,8)
        self.eye=self.zeros(n,2)
        self.skin=self.rand(n,3)*.66+.33
        self.mark=self.zeros(m,4)
        self.install_gate()
        configure(self)
        self.sound=self.zeros(m,64)
        self.chem=self.zeros(m,16)
        terrain=self.rand(m)
        for _ in range(6):terrain=.3*terrain+.7*terrain[self.adj].mean(1)
        self.height=(terrain-terrain.mean())/terrain.std()
        self.rock=(self.height>1.55)|(self.rand(m)<.025)
        self.rock[self.pos]=False
        self.wet=(self.height<-.78).float()
        self.fertility=(.92-self.height.abs()*.3).clamp(.03,1)*(~self.rock)
        self.plant=self.rand(m)*self.fertility
        self.seed=self.rand(m)*.15*self.fertility
        # mass, hardness, hydration, 8 chemical concentrations
        self.obj=self.rand(m,22)
        self.obj[:,0]=.25+self.obj[:,0]*.65
        self.obj[:,11]+=.2
        self.obj[:,15:]=0
        self.obj[:,16]=1
        self.obj[:,17]=.3+self.rand(m)*.9
        self.loose=self.zeros(m)
        self.obj*=((self.rand(m)<.09)&~self.rock)[:,None]
        self.owner=self.cells*0
        self.change=self.zeros(m)
        self.update_environment()
        self.occupy()
        pascal.setup(self)

    def install_gate(self):
        if hasattr(self,'gate_gene'):return
        gen=T.Generator(device=self.d).manual_seed(self.c.seed+59847)
        self.gate_gene=T.randn(self.n,49,device=self.d,generator=gen)/7
        self.gate_gene[:,48]=0
        self.gate_head=self.gate_gene.clone()
        self.gate_trace=self.zeros(self.n,49)
    def rand(self,*shape):
        return T.rand(shape,device=self.d,generator=self.rng)
    def normal(self,*shape):
        return T.randn(shape,device=self.d,generator=self.rng)
    def zeros(self,*shape):
        return T.zeros(shape,device=self.d)
    def fresh(self,k):
        g=T.empty(k,P,device=self.d)
        j=0
        for a,b in SHAPES:
            g[:,j:j+a*b].normal_(0,1/math.sqrt(b),generator=self.rng)
            j+=a*b
        return g
    def offset(self,p,v):
        return ((p//self.s+v[...,1])%self.s)*self.s+(p%self.s+v[...,0])%self.s
    def near(self,p,h):
        return self.offset(p,self.dir[h%8])
    def occupy(self):
        self.occ=T.full((self.m,),-1,dtype=T.long,device=self.d)
        self.occ.scatter_reduce_(0,self.pos,T.where(self.alive,self.i,-1),'amax')
    def win(self,target,valid):
        # rotating deterministic priority, including inactive slots
        rank=(self.i+self.t)%self.n
        table=T.full_like(self.cells,self.n)
        table.scatter_reduce_(0,target,T.where(valid,rank,self.n),'amin')
        return valid&(table[target]==rank)
    def update_environment(self):
        t=2*math.pi*self.t/self.c.day
        self.light=.55+.45*math.cos(t)
        self.temp=.45+.25*math.sin(t)+self.c.climate-.08*self.height
        self.moist=(self.wet+.38-.19*self.height+.21*math.sin(t/7)-.3*self.c.climate).clamp(0,1)
        self.wall=self.rock|(self.obj[:,0]>.96)
        level=self.c.pressure_level
        if level:
            assert 0<=level<=1.5 and self.c.season>0
            if not hasattr(self,'longitude'):
                self.longitude=(self.cells%self.s).float()*(2*math.pi/self.s)
                self.latitude=(self.cells//self.s).float()*(2*math.pi/self.s)
            phase=2*math.pi*self.t/self.c.season
            # Smooth, toroidal rain fronts and seasonal aridity. No population feedback.
            ridge=(2*self.longitude+phase+1.4*(self.latitude*3).sin()).cos()
            band=(self.latitude*2-phase*2+.8*self.longitude.sin()).sin()
            rain=(.50+.36*ridge+.23*band+.13*math.cos(phase)).clamp(0,1)
            self.dryness=1-rain
            self.moist=(self.moist-level*(.06+.37*self.dryness)).clamp(0,1)
            self.temp+=level*(.25*self.dryness+.06)
            self.growth_scale=(1-level*(.08+.64*self.dryness)).clamp(.06,1)
    def ecology(self):
        self.flow()
        self.update_environment()
        if self.t%4==0:
            self.seed=(.94*self.seed+.048*self.plant[self.adj].mean(1)+
                       .02*(self.rand(self.m)<.018)).clamp(0,1)*~self.wall
        rate=self.c.growth*self.fertility*(.25+self.moist)*self.light
        if self.c.pressure_level:rate*=self.growth_scale
        self.plant=(self.plant+rate*(self.plant+3*self.seed+.08)*(1-self.plant)
                    -.003*(self.temp-.55).abs()*self.plant).clamp(0,1)*~self.wall

    def learn(self,dead):
        self.reward=T.where(dead,self.c.death,self.c.survival)*self.alive
        if self.c.mode=='evo':return
        # Delayed TD: bootstrap previous transition on current state. Terminal transition has no bootstrap.
        f=T.cat([self.hidden,T.ones_like(self.hidden[:,:1])],1)
        td=(self.c.survival*self.c.decision+.99**self.c.decision*self.pred-self.value).clamp(-2,2)*self.alive*(self.age>self.c.decision)*self.deciding
        self.gate_head.addcmul_(self.gate_trace,td[:,None],value=self.c.lr)
        if self.deciding:
            self.gate_trace.mul_(.91).addcmul_(self.gate_eps[:,None],f,value=1/self.c.gate_noise)
        self.gate_head.addcmul_(self.gate_trace,((self.reward-self.pred)*dead)[:,None],value=self.c.lr).clamp_(-2,2)
        if self.fast:
            self.fast.learn(self,f,td,dead)
            if self.deciding:self.value=self.pred
            self.prev_f=f
            return
        actor=self.head[:,:114]
        actor.addcmul_(self.trace,td[:,None,None],value=self.c.lr)
        self.head[:,114].addcmul_(self.prev_f if hasattr(self,'prev_f') else f,
                                 td[:,None],value=self.c.lr*3)
        if self.deciding:self.trace.mul_(.91).addcmul_(self.eps[:,:,None],f[:,None,:],value=1/self.c.noise)
        term=(self.reward-self.pred)*dead
        actor.addcmul_(self.trace,term[:,None,None],value=self.c.lr)
        self.head[:,114].addcmul_(f,term[:,None],value=self.c.lr*3)
        self.head.clamp_(-2,2)
        if self.deciding:self.value=self.pred
        self.prev_f=f

    def transmit(self):
        a=self.a
        emit=a[:,25:105].relu()*(self.alive&(self.uid!=self.c.isolate))[:,None]
        # one sender per cell; inactive slots can share an address
        src=emit[self.occ.clamp_min(0)]*(self.occ>=0)[:,None]
        forward=self.heading[self.occ.clamp_min(0)].round().long()
        if self.fast:return self.fast.fields(self,src,forward)
        field=self.zeros(self.m,64)
        for k in range(4):
            j=self.adj[:,k]
            gain=.56+.4*((forward[j]-2*k-4)*math.pi/4).cos()
            field+=self.sound[j]*.205+src[j,:64]*gain[:,None]
        self.sound=(field+.15*src[:,:64])*(~self.wall[:,None])
        self.chem=(.65*self.chem+.29*self.chem[self.adj].mean(1)+src[:,64:])*(~self.wall[:,None])

    def act(self):
        a=self.a
        self.heading=(self.heading+a[:,2]*1.7)%8
        self.acc=a[:,:2].norm(dim=1).clamp_max(1)
        self.phase+=self.acc*(1-.28*self.wet[self.pos])/(1+.18*self.hand[:,:,0].sum(1))
        j=self.near(self.pos,(self.heading+T.atan2(a[:,1],a[:,0])*4/math.pi).round().long())
        ancillary=extensions.apply(self)
        attempt=(self.phase>=1)&self.alive
        ok=self.win(j,attempt&~self.wall[j]&(self.occ[j]<0))
        self.pressure=(attempt&~ok).float()
        self.phase-=attempt.float()
        self.pos=T.where(ok,j,self.pos)
        self.occupy()
        self.manipulate()
        p=self.pos
        take=a[:,21].relu()
        bite=T.minimum(self.plant[p],.105*take)
        release=T.minimum(self.body.clamp_min(0),.009*a[:,22].relu())
        cell=self.occ.clamp_min(0)
        meal=T.minimum(self.loose[p],.22*take)
        self.loose-=meal[cell]*(self.occ>=0)
        self.plant-=bite[cell]*(self.occ>=0)
        self.seed=(self.seed+release[cell]*(self.occ>=0)*2).clamp_max(1)
        load=self.hand[:,:,0].sum(1)
        cost=ancillary+.005+.003*self.acc+.0008*load+.0002*a[:,89:105].relu().mean(1)+self.voice_cost+.0006*a[:,3:21].abs().mean(1)+self.work+.002*a[:,105:113].abs().mean(1)+.0005*a[:,21:25].abs().mean(1)+.0002*a[:,113].relu()
        level=self.c.pressure_level
        extra=0.
        if level:
            cost+=level*(.0015+.002*take+.0008*self.acc)
            extra=level*(.0008+.0018*self.dryness[p])
            # Absorption draws from the accessible wet layer. Dry soil supplies no water.
            drawn=.095*a[cell,23].relu()*self.moist*(self.occ>=0)
            self.wet=(self.wet-level*drawn).clamp_min(0)
        self.body=(self.body+(.52*bite+.86*meal-cost-release)*self.alive).clamp(0,1.6)
        self.water=(self.water+(.095*a[:,23].relu()*self.moist[p]-.012*a[:,24].relu()-.0025-.001*self.acc-extra)*self.alive).clamp(0,1.3)
        self.wet=(self.wet+.012*a[cell,24].relu()*(self.occ>=0)*self.water[cell].clamp_max(1)).clamp_max(1)
        damage=.026*((self.body<=0).float()+(self.water<=0).float())+.005*self.pressure
        damage+=.008*(self.temp[p].abs()-1).relu()+.018*(self.age/self.c.lifespan).pow(5)
        self.hp=(self.hp+(.002-damage)*self.alive).clamp(0,1)
        self.age+=self.alive
        return self.alive&((self.hp<=0)|(self.age>=self.c.lifespan))

    def inherit(self,kids,parents,mates):
        for start in range(0,len(kids),128):
            sl=slice(start,start+128)
            dst,src=kids[sl],parents[sl]
            if self.c.mode=='rl':
                g=self.fresh(len(dst))
            else:
                g=self.genome[src]
                if self.c.crossover:
                    g=T.where(self.rand(*g.shape)<.5,g,self.genome[mates[sl]])
                if self.c.mutation:
                    g.addcmul_(self.normal(*g.shape),(self.rand(*g.shape)<self.c.mutation).float(),value=self.c.sigma)
            self.genome[dst]=g
            self.head[dst]=g[:,-5635:].reshape(-1,115,49)

    def replace(self,dead):
        gone=self.i[dead]
        if len(gone):
            self.events.extend(['death',self.t+1,*row] for row in
                T.stack([self.uid[gone],self.age[gone],self.gen[gone]],1).tolist())
            self.deaths+=len(gone)
            # Return organic mass to seed bank and merge carried matter at death site
            j=self.pos[gone]
            self.seed[j]=(self.seed[j]+.22).clamp_max(1)
            piles=T.cat([self.obj[j,None],self.hand[gone]],1)
            mass=piles[:,:,:1].sum(1)
            self.obj[j]=T.cat([mass,(piles[:,:,1:]*piles[:,:,:1]).sum(1)/mass.clamp_min(.001)],1)
            self.obj[j,13:]=piles[T.arange(len(j),device=self.d),piles[:,:,0].argmax(1),13:]
            self.owner[j]=0
            self.hand[gone]=0
            self.alive[gone]=False
            self.hidden[gone]=0
            self.a[gone]=0
            self.occupy()
        wish=self.alive&(self.uid!=self.c.isolate)&(self.a[:,113]>.22)&(self.age>=32)&(self.body>.91)&(self.water>.55)&(self.hp>.45)
        target=self.near(self.pos,(self.heading.round().long()+4)%8)
        candidates=self.i[self.win(target,wish&(self.occ[target]<0)&~self.rock[target]&(self.obj[target,0]<=.96))]
        if not len(candidates):return
        free=self.i[~self.alive]
        if not len(free):return
        if len(candidates)>len(free):
            candidates=candidates[T.randperm(len(candidates),device=self.d,generator=self.rng)[:len(free)]]
        par=candidates
        kids=free[:len(par)]
        mates=par
        if self.c.crossover and self.c.mode!='rl':
            nb=self.occ[self.adj[self.pos[par]]]
            nb=T.where(wish[nb.clamp_min(0)],nb,-1).amax(1)
            mates=T.where(nb<0,par,nb)
        self.inherit(kids,par,mates)
        gene=self.gate_gene[par]
        if self.c.mode=='rl':gene=self.normal(*gene.shape)/7
        else:
            if self.c.crossover:gene=T.where(self.rand(*gene.shape)<.5,gene,self.gate_gene[mates])
            gene+=self.normal(*gene.shape)*self.c.sigma*(self.rand(*gene.shape)<self.c.mutation)
        self.gate_gene[kids]=gene
        self.gate_head[kids]=gene
        self.gate_trace[kids]=0
        if self.fast:self.fast.refresh(self,kids)
        extensions.inherit(self,kids,par,mates)
        self.pos[kids]=target[par]
        self.parent[kids]=self.uid[par]
        self.mate[kids]=self.uid[mates]*(mates!=par)
        self.gen[kids]=1+T.maximum(self.gen[par],self.gen[mates])
        self.uid[kids]=self.seq+1+self.i[:len(kids)]
        self.seq+=len(kids)
        self.births+=len(kids)
        self.events.extend(['birth',self.t+1,*row] for row in
            T.stack([self.uid[kids],self.parent[kids],self.mate[kids],self.gen[kids]],1).tolist())
        for v in (self.body,self.water):
            v[kids]=.43*v[par]
            v[par]*=.53
        self.skin[kids]=self.rand(len(kids),3)*.66+.33
        self.morph[kids]=self.morph[par]
        self.heading[kids]=self.rand(len(kids))*8
        self.hp[kids]=1
        for v in (self.age,self.joints,self.eye,self.hidden,self.trace,self.value,self.pressure,self.acc,self.phase,self.hand,
                  self.x,self.a,self.features):
            v[kids]=0
        self.alive[kids]=True
        self.occupy()
    @T.no_grad()
    def step(self):
        self.ecology()
        self.deciding=(self.t%self.c.decision==0 or self.refresh)
        if self.deciding:
            self.sense()
            self.think()
        self.transmit()
        dead=self.act()
        self.learn(dead)
        self.replace(dead)
        self.wall=self.rock|(self.obj[:,0]>.96)
        self.t+=1

    def isolate_one(self,uid):
        keep=self.alive&(self.uid==uid)
        if not keep.any():raise ValueError('UID is not living')
        self.alive=keep
        self.a[~keep]=0
        self.sound.zero_()
        self.chem.zero_()
        self.c.isolate=uid
        self.occupy()
        self.refresh=True

    def save(self,path):
        state={k:v for k,v in vars(self).items() if isinstance(v,(T.Tensor,int,float,list))}
        T.save(dict(config=asdict(self.c),state=state,rng=self.rng.get_state()),str(path)+'.tmp')
        os.replace(str(path)+'.tmp',path)
    @classmethod
    def load(cls,path,backend=None):
        data=T.load(path,weights_only=True)
        w=cls(Config(**data['config']),True)
        vars(w).update(data['state'])
        w.rng.set_state(data['rng'])
        if backend:w.c.backend=backend
        w.install_gate()
        pascal.setup(w)
        return w

