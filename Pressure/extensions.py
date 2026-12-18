"""Optional peripheral genes. Register (input count, output count, sample, apply).
apply returns nonnegative energy expenditure and may modify local physical state.
"""
import torch as T

def thermal(w):
    h=w.heading.round().long()
    return w.temp[w.near(w.pos[:,None],h[:,None]+T.arange(0,8,2,device=w.d))]

def brake(w,y):
    pressure=y[:,0].relu()
    w.phase*=1-.7*pressure
    return .002*pressure

REGISTRY={'thermal':(4,0,thermal,None),'brake':(0,1,None,brake)}

def install(w):
    for key in w.c.extras:
        ni,no,_,_=REGISTRY[key]
        if not hasattr(w,'gene_'+key):
            # A separate initialization stream leaves shared RNG state untouched.
            rng=T.Generator(device=w.d).manual_seed(w.c.seed+sum(map(ord,key)))
            g=T.randn(w.n,ni*88+no*49,device=w.d,generator=rng)*.025
            setattr(w,'gene_'+key,g)
            setattr(w,'raw_'+key,w.zeros(w.n,ni))
            setattr(w,'action_'+key,w.zeros(w.n,no))
        masks=[key not in b.get('disabled',[])+w.c.disabled for b in w.c.profiles or [{}]]
        setattr(w,'mask_'+key,T.tensor(masks,device=w.d))
def sense(w,x):
    for key in w.c.extras:
        ni,no,read,_=REGISTRY[key]
        if not ni:continue
        data=getattr(w,'raw_'+key)
        if w.refresh or w.t%w.c.periods.get(key,1)==0:
            data.copy_(read(w).clamp(-2,2)*getattr(w,'mask_'+key)[w.morph,None])
        g=getattr(w,'gene_'+key)[:,:88*ni].reshape(-1,88,ni)
        x+=T.bmm(g,data.unsqueeze(2)).squeeze(2)
    return x
def decide(w):
    for key in w.c.extras:
        ni,no,_,_=REGISTRY[key]
        if not no:continue
        g=getattr(w,'gene_'+key)[:,88*ni:].reshape(-1,no,49)
        y=w.linear(g,w.hidden).tanh()
        getattr(w,'action_'+key).copy_(y*(getattr(w,'mask_'+key)[w.morph]&w.alive)[:,None])
def apply(w):
    cost=0
    for key in w.c.extras:
        fn=REGISTRY[key][3]
        if fn:cost=cost+fn(w,getattr(w,'action_'+key)).clamp_min(0)
    return cost
def inherit(w,kids,par,mates):
    for key in w.c.extras:
        g=getattr(w,'gene_'+key)
        a=g[par]
        if w.c.mode=='rl':a=w.normal(*a.shape)*.025
        else:
            if w.c.crossover:a=T.where(w.rand(*a.shape)<.5,a,g[mates])
            a+=w.normal(*a.shape)*w.c.sigma*(w.rand(*a.shape)<w.c.mutation)
        g[kids]=a
        getattr(w,'raw_'+key)[kids]=0
        getattr(w,'action_'+key)[kids]=0

