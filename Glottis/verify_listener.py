from engine import T,World,Config
from listener import Listener
import tempfile,numpy as np
with tempfile.TemporaryDirectory() as folder:
    observer=Listener(folder+'/frames',every=2,chunk=5)
    cfg=Config(n=128,capacity=160,side=48,backend='q8',pressure_level=1.,seed=617)
    a=World(cfg);b=World(cfg)
    for t in range(50):
        a.step();observer.step(b)
        for k in ('a','x','hidden','head','uid','body','water','sound','chem','pos','alive','plant'):
            assert T.equal(getattr(a,k),getattr(b,k)),(t,k)
        assert T.equal(a.rng.get_state(),b.rng.get_state())
    assert a.events==b.events
    for k,v in vars(a).items():
        if isinstance(v,T.Tensor):assert T.equal(v,getattr(b,k)),k
    print('PASS 50 steps | saved tensors, all emissions, memory, RNG, birth/death events match',a.births,a.deaths)
    import pathlib
    n=0
    for f in pathlib.Path(folder+'/frames').glob('pair*.npz'):
        z=np.load(f);n+=len(z['t'])
        assert (z['who'][:,0]!=z['who'][:,1]).all()
        assert np.allclose(z['voice'].sum(1),z['donor'].astype(float).sum(1),atol=.01)
        z.close()
    print('pairs',n);assert n>0


