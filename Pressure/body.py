"""Fixed-capacity homology map. Channels outside each morph are electrically silent."""
import torch as T
import extensions
SENSE=dict(vision=3072,ears=128,odor=64,taste=16,touch=32,inside=16,pose=32)
ACTION=dict(move=3,arms=16,gaze=2,intake=4,voice=64,scent=16,paint=8,birth=1)
def spans(layout):
    j=0
    for key,size in layout.items():
        yield key,slice(j,j+size)
        j+=size

def configure(w):
    c=w.c
    assert len(c.extras)==len(set(c.extras))
    extensions.install(w)
    profiles=c.profiles or [{}]
    inp=[]; out=[]; pixels=[]
    for b in profiles:
        muted=set(c.disabled+b.get('disabled',[]))
        if muted-set(SENSE)-set(ACTION)-set(extensions.REGISTRY):raise ValueError('Unknown module')
        x=T.ones(3360); a=T.ones(114)
        for name,sl in spans(SENSE):
            if name in muted:x[sl]=0
        for name,sl in spans(ACTION):
            if name in muted:a[sl]=0
        channels=b.get('sound',64); scents=b.get('chemical',16)
        arms=b.get('arms',2); joints=b.get('dof',8)
        assert 0<=channels<=64 and 0<=scents<=16 and 0<=arms<=2 and 0<=joints<=8
        a[25+channels:89]=0; a[89+scents:105]=0
        x[3072:3200].view(2,64)[:,channels:]=0
        x[3200:3264].view(4,16)[:,scents:]=0
        arm=a[3:19].view(2,8)
        arm[arms:]=0; arm[:,joints:]=0
        res=b.get('resolution',32)
        assert res in (8,16,32)
        pixels.append(T.arange(32)//(32//res)*(32//res))
        inp.append(x);out.append(a)
    w.input_bank=T.stack(inp).to(w.d)
    w.output_bank=T.stack(out).to(w.d)
    w.pixel_bank=T.stack(pixels).to(w.d)
    if not hasattr(w,'morph'):w.morph=w.i%len(profiles)
    w.morph%=len(profiles)
    w.refresh=True
    for key,period in c.periods.items():
        assert (key in SENSE or key in c.extras) and isinstance(period,int) and period>=1

