"""Numerical and lifecycle regression checks, run on compute capability 6.1."""
from engine import World,Config,T
from pathlib import Path
import tempfile, pascal

def validate():
    c=dict(n=512,capacity=640,side=96,profiles=[{},dict(resolution=8),dict(resolution=16,disabled=['vision'])])
    ref=World(Config(**c))
    fast=World(Config(**c,backend='fast'))
    q=World(Config(**c,backend='q8'))
    for w in (ref,fast,q):
        w.eye.copy_(w.rand(w.n,2)*2-1)
        w.age[2]=2399
        w.step()
    for key in ('x','a','head','trace','sound','chem','hidden'):
        a,b=getattr(ref,key),getattr(fast,key)
        print('fp32',key,'max',float((a-b).abs().max()))
        T.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
    assert T.equal(fast.x,q.x) and T.equal(fast.eps,q.eps)
    err=(fast.a[:512]-q.a[:512]).abs()
    print('Q8 first step action MAE',float(err.mean()),'max',float(err.max()))
    assert err.mean()<.003 and err.max()<.025
    # Directly verify int32 dot products for all 3 slices with independent Torch ops.
    for r,d,o,b in [(88,800,0,0),(96,136,88,17600),(48,136,184,20864)]:
        x=q.normal(q.n,d)
        x[0]=0
        out=q.fast.linear(x,r,o,b)
        g=q.genome[:,392:70880].reshape(q.n,88,801) if o==0 else q.genome[:,70880:-5635].reshape(q.n,144,137)[:,o-88:o-88+r]
        def quant(t):
            mx=t.abs().amax(-1,keepdim=True)
            s=(mx/T.full_like(mx,127)).clamp_min(1e-20)
            return (t/s).round().clamp(-127,127)*s
        actual=q.fast.w[:,b:b+r*d//4].view(T.int8).reshape(q.n,r,d)
        exact=actual.float()*q.fast.s[:,o:o+r,None]
        assert T.equal(exact,quant(g[:,:,:-1])),int((exact!=quant(g[:,:,:-1])).sum())
        expected=(quant(g[:,:,:-1])*quant(x)[:,None,:]).sum(-1)+g[:,:,-1]
        print('DP4A vs fake quant',r,'max',float((out-expected).abs().max()))
        T.testing.assert_close(out,expected,atol=1e-5,rtol=1e-5)
    for _ in range(50):q.step()
    assert q.births>0 and q.deaths>0
    print('births',q.births,'deaths',q.deaths)
    with tempfile.TemporaryDirectory() as td:
        file=Path(td)/'q.pt'
        q.save(file)
        restored=World.load(file)
        assert T.equal(q.fast.w,restored.fast.w)
        assert T.equal(q.fast.s,restored.fast.s)
        for _ in range(5):q.step();restored.step()
        for k,v in vars(q).items():
            if isinstance(v,T.Tensor):assert T.equal(v,getattr(restored,k)),k
        old=World.load(file,'torch')
        old.step()
        assert old.fast is None
    print('Q8 cache refresh, restore, switch to torch: OK')
if __name__=='__main__':validate()
