"""Executable acceptance tests. Controlled actions only in these fixtures."""
import unittest, tempfile, pathlib, os, argparse
from engine import World, Config, T, P, configure
from physics import combine, contact
D=os.getenv('GENESIS_TEST_DEVICE','cuda:0')
def make(n=4,**kw):
    return World(Config(n=n,capacity=n+2,side=40,device=D,**kw))
def flat(w):
    w.rock.zero_();w.wall.zero_();w.obj.zero_();w.heading.zero_()
    w.wet.zero_();w.pos[:2]=T.tensor([410,412],device=D);w.occupy()
    return w
def bar(w,length,hard,angle):
    b=w.zeros(1,22)
    b[0,[0,1,3,11,12,13,16,17]]=T.tensor([.3,hard,.8,.3,.4,angle,1.,length],device=D)
    return b
class Verification(unittest.TestCase):
    def test_shape_independent_learning(self):
        w=make()
        self.assertEqual(w.genome.size(1),96243)
        self.assertFalse(T.equal(w.genome[0],w.genome[1]))
        old=w.genome.clone()
        w.step()
        self.assertEqual(w.x.size(1),3360);self.assertEqual(w.a.size(1),114)
        h=w.hidden[1].clone()
        w.hidden[0].add_(1)
        self.assertTrue(T.equal(h,w.hidden[1]))
        w.head[0].zero_()
        self.assertTrue(T.equal(w.head[1].flatten(),old[1,-5635:]))
        w.step()
        self.assertFalse(T.equal(w.head[1].flatten(),old[1,-5635:]))
        self.assertTrue(T.equal(w.genome,old))
        self.assertTrue(w.head.isfinite().all())
        for mode in ['rl','evo']:
            x=make(mode=mode); y=x.head.clone()
            x.step();x.step()
            self.assertEqual(T.equal(y,x.head),mode=='evo')
    def test_inheritance(self):
        for mode,rate in [('evo',0.),('hybrid',.05),('rl',0.)]:
            w=flat(make(1,mode=mode,mutation=rate))
            w.body[0]=1.;w.age[0]=45;w.a[0,-1]=1
            w.head[0]+=1
            w.replace(w.i<0)
            self.assertEqual((w.births,int(w.parent[1]),int(w.gen[1])),(1,1,1))
            self.assertTrue(T.equal(w.head[1].flatten(),w.genome[1,-5635:]))
            self.assertAlmostEqual(float(w.body[:2].sum()),.96,5)
            ratio=float((w.genome[0]!=w.genome[1]).float().mean())
            self.assertAlmostEqual(ratio,1 if mode=='rl' else rate,delta=.005)
            self.assertFalse(w.hidden[1].any())
        w=flat(make(2,mode='hybrid',crossover=True,mutation=0))
        w.pos[1]=450;w.occupy();w.age[:2]=40;w.a[:2,-1]=1;w.body[:2]=1
        w.replace(w.i<0)
        self.assertEqual(int(w.mate[2]),2)
        self.assertAlmostEqual(float((w.genome[2]==w.genome[0]).float().mean()),.5,delta=.01)
    def test_rewards(self):
        for survival in [0.,.01]:
            w=make(2,survival=survival,lifespan=3)
            w.age[0]=2;w.step()
            self.assertEqual(w.deaths,1);self.assertFalse(w.alive[0])
            self.assertEqual(float(w.reward[0]),-100.)
            self.assertAlmostEqual(float(w.reward[1]),survival)
            self.assertEqual(float(w.reward[2]),0.)
            w.step();self.assertEqual(float(w.reward[0]),0.)
    def test_signals_and_vision(self):
        w=flat(make(2));w.pos[1]=451;w.occupy()
        w.a[0,25]=1;w.a[0,89]=.7
        w.transmit();w.sense()
        self.assertGreater(w.sound[411,0],w.sound[409,0])
        self.assertGreater(float(w.x[1,3072]),.8)
        w.a.zero_();w.transmit();w.sense()
        self.assertGreater(w.chem[411,0],0);self.assertLess(w.chem[410,0],.7)
        self.assertGreater(float(w.x[1,3200:3264].abs().sum()),0)
        w.c.block=True;w.sense()
        self.assertLess(float(w.x[:,3072:3200].abs().max()),.05)
        self.assertFalse(w.x[:,3200:3264].any())
        w.wall[411]=True;w.sense()
        self.assertFalse(w.x[0,:3072].view(32,32,3)[:-1,16].any())
        w=flat(make(2));w.a[:2,88]=1;w.transmit()
        self.assertAlmostEqual(float(w.sound[411,63]),1.12,places=5)
    def test_marks_and_collision(self):
        w=flat(make(2));w.a[0,110]=1;w.paint()
        self.assertEqual(float(w.mark[410,3]),1.)
        w.flow();self.assertLess(float(w.mark[410,3]),1.)
        w.a.zero_();w.a[0,111]=1;w.paint()
        self.assertEqual(float(w.mark[410,3]),0.)
        w.a.zero_();w.a[0,0]=1;w.a[1,0]=-1;w.phase.zero_();w.act()
        self.assertEqual(len(w.pos[:2].unique()),2);self.assertEqual(int((w.pos[:2]==411).sum()),1)
    def test_material_return(self):
        w=flat(make(1))
        shaft=bar(w,1.25,.28,0.)
        edge=bar(w,.72,.95,1.57)
        gains=[]
        for label,item in [('bare',shaft*0),('single',shaft),
            ('weak',combine(shaft,edge,w.zeros(1))),('tight',combine(shaft,edge,w.zeros(1)+1))]:
            u=flat(make(1));u.plant.fill_(1);u.body.fill_(.5)
            u.hand[0,0]=item[0];u.a[0,5]=-.8;u.a[0,8]=1.;u.a[0,21]=1
            u.act()
            gains.append(float(u.body[0]-.5))
            print(label,'harvest,wear,work,net energy',*[round(float(v[0]),6) for v in [u.harvest,u.wear,u.work]],round(gains[-1],6))
        self.assertGreater(gains[3],max(gains[:3]))
        w.obj[410]=shaft[0];w.hand[0,0]=edge[0];w.a[0,5]=-.8;w.a[0,6]=-1
        w.manipulate();self.assertEqual(int(w.joined[0]),1)
        w.a[0,6]=1;w.a[0,10]=1;w.manipulate()
        self.assertAlmostEqual(float(w.obj[410,0]),.3,5)
        self.assertAlmostEqual(float(w.hand[0,0,0]),.3,5)
    def test_seed_resume(self):
        a=make(16);b=make(16)
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'save.pt'
            for _ in range(35):a.step();b.step()
            a.save(path);c=World.load(path)
            for _ in range(12):a.step();b.step();c.step()
            for key,x in vars(a).items():
                if isinstance(x,T.Tensor):
                    for y in (b,c):self.assertTrue(T.equal(x,getattr(y,key)),key)
            self.assertEqual(a.events,c.events)
            self.assertEqual(len(a.pos[a.alive].unique()),int(a.alive.sum()))
    def test_ablation_migration(self):
        w=make(profiles=[dict(resolution=16,sound=16,arms=1),{}],decision=2,periods={'vision':4})
        w.step()
        self.assertFalse(w.a[0,41:89].any());self.assertFalse(w.a[0,11:19].any())
        img=w.x[:,:3072].clone();w.step();w.step()
        self.assertTrue(T.equal(img,w.x[:,:3072]))
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'m.pt';w.save(p);b=World.load(p)
            b.c.profiles=[{},{}];configure(b)
            self.assertTrue(T.equal(w.genome,b.genome));self.assertTrue(T.equal(w.head,b.head))
            w.refresh=True;w.step();b.step()
            print('expanded profile mean abs movement change',float((w.a[0,:3]-b.a[0,:3]).abs().mean()))
            self.assertFalse(T.equal(w.a[0],b.a[0]));self.assertTrue(T.equal(w.a[1],b.a[1]))
        w.isolate_one(1);w.c.disabled=['paint','ears','arms'];configure(w);w.step()
        self.assertFalse(w.x[:,3072:3200].any());self.assertEqual(int(w.alive.sum()),1)
        self.assertFalse(w.a[:,105:113].any())
    def test_material_motion(self):
        w=flat(make(1));w.obj[411]=bar(w,.8,.7,0.)[0]
        w.a[0,3]=.5;w.a[0,8]=1
        w.manipulate()
        self.assertAlmostEqual(float(w.obj[412,0]),.3,5)
        w.a[0,5]=1;w.a[0,8]=-1;w.manipulate()
        self.assertAlmostEqual(float(w.obj[411,0]),.3,5)
        w.a[0,5]=0;w.a[0,8]=0;w.a[0,7]=.8;w.manipulate()
        self.assertGreater(float(w.obj[411,13]),.7)
        w.a[0,6]=1;w.manipulate()
        self.assertAlmostEqual(float(w.hand[0,0,0]),.3,5)
        w.a.zero_();w.a[0,0]=1;w.phase[0]=.8;w.act()
        self.assertEqual(int(w.pos[0]),411)
        self.assertAlmostEqual(float(w.hand[0,0,0]),.3,5)
    def test_flow_seed_obstruction(self):
        w=flat(make(1));w.height.zero_();w.seed.zero_()
        w.wet[418]=1;w.seed[418]=1;w.wall[417]=True
        w.obj[418]=bar(w,1.,.6,0.)[0];w.obj[418,11]=1
        w.flow()
        self.assertGreater(float(w.seed[419]),0)
        self.assertEqual(float(w.wet[417]),0)
        self.assertGreater(float(w.wet[419]),0)
        self.assertAlmostEqual(float(w.obj[419,0]),.3,5)
        w.t=1;w.plant[419]=0;w.fertility[419]=1;w.ecology()
        self.assertGreater(float(w.plant[419]),0)
    def test_randomization(self):
        a=make(24);b=make(24,shuffle=True)
        for w in (a,b):
            w.sound[:,0]=w.cells.float()/w.m
            w.sense();w.think()
        self.assertFalse(T.equal(a.x[:,3072],b.x[:,3072]))
        self.assertTrue(T.equal(a.eps,b.eps))
    def test_optional_ports(self):
        a=make();b=make(extras=['thermal','brake'],disabled=['thermal','brake'])
        for _ in range(3):a.step();b.step()
        for k in ['genome','head','hidden','a','pos','body']:
            self.assertTrue(T.equal(getattr(a,k),getattr(b,k)),k)
        a.c.extras=['thermal','brake'];configure(a);a.step();b.step()
        self.assertTrue(a.raw_thermal.any());self.assertTrue(a.action_brake.any())
        self.assertFalse(T.equal(a.a,b.a))
        print('extra ports mean abs action change',float((a.a-b.a).abs().mean()))
        self.assertTrue(T.equal(a.genome,b.genome))
        with tempfile.TemporaryDirectory() as folder:
            file=pathlib.Path(folder)/'ex.pt';a.save(file);x=World.load(file)
            x.step();a.step()
            self.assertTrue(T.equal(a.a,x.a))
    def test_interface(self):
        import genesis as g
        with tempfile.TemporaryDirectory() as d:
            args=argparse.Namespace(save_every=0,record=1,resume=None,out=d)
            g.lab=g.Lab(make(sample=1),pathlib.Path(d),args)
            client=g.app.test_client()
            for cmd in ['step','save','step','restore']:
                r=client.post('/control',json=dict(cmd=cmd),headers={'X-Genesis':'1'})
                self.assertEqual(r.status_code,200)
                if cmd=='step':
                    with client.get('/frame/0') as frame:self.assertEqual(frame.status_code,200)
            self.assertEqual(client.get('/state').json['t'],1)
            with client.get('/export/metrics') as r:self.assertEqual(r.status_code,200)
if __name__=='__main__':
    print(D,P,T.__version__)
    unittest.main(verbosity=2)

