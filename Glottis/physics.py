"""Local material law. Each grid stack is a reduced-order aggregate."""
import torch as T

def combine(a,b,clamp):
    # a is stationary, b is incoming. Store last joint geometry & head material.
    m=a[:,0]+b[:,0]
    mixed=(a*a[:,:1]+b*b[:,:1])/m[:,None].clamp_min(.0001)
    mixed[:,0]=m
    mixed[:,11]=a[:,11]+b[:,11]
    mixed[:,13]=a[:,13]
    align=(b[:,13]-a[:,13]).cos()
    mixed[:,15]=(.15+.55*clamp.relu()+.3*T.minimum(a[:,12],b[:,12])).clamp_max(1)
    mixed[:,17]=a[:,17]+(.3+.6*align.abs())*b[:,17]
    mixed[:,18]=b[:,0]
    mixed[:,19]=b[:,1]
    mixed[:,20]=align
    mixed[:,21]=b[:,17]
    return T.where((a[:,0]>0)[:,None],mixed,b)

def contact(item,force,angle):
    mass,hard,wet=item[:,:3].unbind(1)
    joint,life,length,attached,tip,align=item[:,15:21].unbind(1)
    bonded=attached>0
    edge=T.where(bonded,tip,hard)
    leverage=length.clamp_max(3)*T.where(bonded,joint*(1.4-.6*align.abs()),.65)
    area=(item[:,11]/(.2+length)).clamp(.08,2)
    alignment=.35+.65*(item[:,13]-angle).cos().abs()
    resistance=mass*(.25+item[:,12])+.2*area
    effective=force/(1+.28*resistance)
    mineral=item[:,3]
    stress=effective*alignment*(.12+life*leverage*(.2+edge+.25*mineral)/(area+.28))
    harvest=(.18*stress*(1-.22*wet)).clamp(0,.42)
    wear=stress*.012*(1.3-edge+.2*wet)/(joint+.35)
    cost=.002*force*(1+resistance+.35*length)+.002*wear
    return harvest,wear,cost

class Physics:
    def flow(self):
        self.mark[:,3]*=.9992
        self.loose*=.993
        if self.t%4:return
        j=self.adj
        level=self.height*.18+self.wet
        flux=(level[:,None]-level[j]).clamp(-.1,.1)*.18
        flux*=~(self.wall[:,None]|self.wall[j])
        self.wet=(self.wet-flux.sum(1)+.006*((self.height<-.78).float()-self.wet)).clamp(0,1)
        self.obj[:,14].lerp_(self.temp,.05)
        self.obj[:,2].lerp_(self.wet,.025)
        self.seed=(self.seed-(flux.relu()*self.seed[:,None]+flux.clamp_max(0)*self.seed[j]).sum(1)).clamp(0,1)
        # buoyant drift on alternating disjoint edges
        k=(self.t//4)%4
        dest=j[:,k]
        parity=(self.cells%self.s if k%2==0 else self.cells//self.s)
        drift=((parity%2)==0)&(parity<self.s-1)&(flux[:,k]>.009)&(self.wet>.3)
        drift&=(self.obj[:,11]*self.wet>self.obj[:,0])&(self.obj[:,0]>0)&~self.wall&(self.obj[dest,0]==0)
        src=j[:,(k+2)%4]
        for arr in [self.obj,self.owner]:
            mask=drift[:,None] if arr.ndim==2 else drift
            arr.copy_(T.where(mask[src],arr[src],T.where(mask,0,arr)))

    def paint(self):
        u=self.a[:,105:113]
        j=self.near(self.pos,(self.heading+u[:,0]*4).round().long())
        j=T.where(u[:,1]>0,j,self.pos)
        ok=self.win(j,self.alive&((u[:,5]>0)|(u[:,6]>0)))
        idx=j[ok]
        old=self.mark[idx]
        ink=u[ok,5:6].relu()
        alpha=old[:,3:]*(1-u[ok,6:7].relu())*(1-ink)
        color=(u[ok,2:5]+1)*.5
        color=T.lerp(color,1-color,u[ok,7:8].relu())
        self.mark[idx]=T.cat([(old[:,:3]*alpha+color*ink)/(alpha+ink).clamp_min(.00001),alpha+ink],1)

    def manipulate(self):
        self.eye=(self.eye+self.a[:,19:21]*.45).clamp(-1,1)
        self.paint()
        self.transfers=self.i*0
        self.moves=self.i*0
        self.work=self.zeros(self.n)
        self.harvest=self.zeros(self.n)
        self.joined=self.i*0
        self.wear=self.zeros(self.n)
        for k in range(2):
            controls=self.a[:,3+8*k:11+8*k]
            self.joints[:,k].lerp_(controls,.55)
            shoulder,elbow,reach,grip,spin,strike,bond,split=controls.unbind(1)
            h=(self.heading+(-1 if k==0 else 1)+2*shoulder).round().long()
            mid=self.near(self.pos,h)
            j=self.near(mid,h+(2*elbow).round().long())
            j=T.where(reach<-.35,self.pos,T.where((reach>.35)&~self.wall[mid],j,mid))
            hand=self.hand[:,k]
            hand[:,13]+=spin*(hand[:,0]>0)
            item=self.obj[j]
            carrying=hand[:,0]>0
            exists=item[:,0]>0
            pick=(grip>.2)&~carrying&exists&((item[:,0]*(.7+item[:,12])<1.2+grip)|(split>.65))
            drop=(grip<-.2)&carrying&~self.rock[j]&((self.occ[j]<0)|(hand[:,0]+item[:,0]<=.96))
            hit=strike.relu()*self.alive
            ok=self.win(j,self.alive&(pick|drop|(strike.abs()>0)|(spin.abs()>.4)))
            pick&=ok; drop&=ok
            self.transfers=T.where(pick&(self.owner[j]!=self.uid),self.owner[j],self.transfers)
            self.moves+=pick.long()+drop.long()
            self.joined+=(drop&exists).long()
            harvest,wear,cost=contact(hand,hit*ok,h*T.pi/4)
            self.work+=cost+.0008*hand[:,0]*spin.abs()
            self.wear+=wear*carrying
            self.harvest+=T.minimum(self.plant[j],harvest)
            idx=j[ok]
            amount=T.minimum(self.plant[idx],harvest[ok])
            self.plant[idx]-=amount
            self.loose[idx]+=amount
            self.height[idx]-=.025*amount
            hand[:,16]=(hand[:,16]-wear).clamp_min(0)
            hand[:,15]=(hand[:,15]-wear*.4).clamp_min(0)
            item[:,13]+=spin*~carrying
            fracture=pick&((split>.32)|(item[:,16]<=0))&(item[:,0]>.09)
            part=T.where(item[:,18]>0,item[:,18]/item[:,0].clamp_min(.001),.5).clamp(.05,.95)
            fraction=T.where(fracture,part,1.)
            taken=item.clone()
            for col in (0,11,17):
                taken[:,col]*=fraction
                item[:,col]*=1-fraction
            taken[:,1]=T.where(fracture&(taken[:,18]>0),taken[:,19],taken[:,1])
            taken[:,15:22]=T.where(fracture[:,None],0,taken[:,15:22])
            taken[:,16]=T.where(fracture,.72,taken[:,16])
            taken[:,17]=T.where(fracture,item[:,17]*fraction/(1-fraction).clamp_min(.05),taken[:,17])
            remainder=T.where(fracture[:,None],item,T.zeros_like(item))
            remainder[:,18:]=0
            new=T.where(drop[:,None],combine(self.obj[j],hand,bond),
                        T.where(pick[:,None],remainder,self.obj[j]))
            new[:,13]+=spin*(~carrying&~pick&exists)
            self.obj[idx]=new[ok]
            self.owner[idx]=T.where(drop[ok],self.uid[ok],T.where(pick[ok],0,self.owner[idx]))
            hand.copy_(T.where(pick[:,None],taken,T.where(drop[:,None],0,hand)))
            self.change[idx]+=(pick|drop)[ok].float()+amount
            # Linear impulse away from or toward the shoulder; no secondary overlaps
            dest=T.where(strike>0,self.near(j,h),self.near(j,h+4))
            push=ok&~pick&~drop&exists&(strike.abs()>.38+self.obj[j,12]*self.obj[j,0])
            push&=~self.rock[dest]&(self.occ[dest]<0)&(self.obj[dest,0]==0)
            push=self.win(dest,push)
            src,dst=j[push],dest[push]
            self.obj[dst]=self.obj[src]; self.obj[src]=0
            self.owner[dst]=self.uid[push]; self.owner[src]=0
            self.work+=push.float()*.003
            self.change[dst]+=1
            self.wall=self.rock|(self.obj[:,0]>.96)

