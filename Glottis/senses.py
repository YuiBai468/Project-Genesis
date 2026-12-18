import torch as T
from body import spans,SENSE
import extensions

class Sensors:
    def rgb(self):
        p,w,h=self.plant,self.wet,self.height
        rgb=T.stack([.32+.04*h-.14*p-.22*w,.25+.55*p+.11*w,.16+.04*p+.47*w],1)
        rgb.masked_fill_(self.rock[:,None],.48)
        coat=self.obj[:,3:6]*.6+.25+.1*self.obj[:,13:14].cos()
        rgb=T.where((self.obj[:,0]>0)[:,None],coat,rgb)
        rgb=T.lerp(rgb,self.mark[:,:3],self.mark[:,3:])
        rgb=T.where((self.occ>=0)[:,None],self.skin[self.occ.clamp_min(0)],rgb)
        return (rgb*self.light).clamp(0,1)

    def camera(self,h):
        rgb=self.rgb()
        frames=[]
        for start in range(0,self.n,2048):
            sl=slice(start,start+2048)
            look=(h[sl]+self.eye[sl,0].round().long())%8
            grid=self.offset(self.pos[sl,None,None],self.rays[look])
            solid=self.wall[grid]|(self.occ[grid]>=0)
            clear=(solid.int().cumsum(1,dtype=T.int32)-solid.int())==0
            pix=self.pixel_bank[self.morph[sl]]
            idx=pix[:,:,None]*32+pix[:,None,:]
            depth=T.arange(1,33,device=self.d)[None,:,None]
            light=(1-depth*.022)*(depth<=(23+9*self.eye[sl,1,None,None]))
            img=rgb[grid]*(clear*light)[...,None]
            frames.append(img.flatten(1,2).gather(1,idx.flatten(1)[...,None].expand(-1,-1,3))
                          .reshape(-1,32,32,3).flip(1).flatten(1))
        return T.cat(frames)

    def sense(self):
        p=self.pos
        h=self.heading.round().long()%8
        sides=self.near(p[:,None],h[:,None]+T.arange(0,8,2,device=self.d))
        ix=self.i
        if self.c.shuffle:
            src=self.i[self.alive]
            ix=self.i.clone()
            # Separate stream: shuffling must not change action exploration noise.
            random=T.Generator(device=self.d).manual_seed(self.c.seed+193*self.t)
            ix[src]=src[T.randperm(len(src),device=self.d,generator=random)]
        mute=(self.uid==self.c.isolate)|self.c.block
        for name,sl in spans(SENSE):
            if not self.refresh and self.t%self.c.periods.get(name,1):continue
            if name=='vision':
                if self.fast:
                    self.fast.camera(self,h)
                    continue
                val=self.camera(h) if name not in self.c.disabled else self.zeros(self.n,3072)
            elif name=='ears':
                val=self.sound[sides[ix][:,[3,1]]].masked_fill(mute[:,None,None],0)+.008*self.normal(self.n,2,64)
            elif name=='odor':
                o=self.chem[sides[ix]]
                val=T.cat([(o[:,:2]+o[:,2:])*.5,o[:,:2]-o[:,2:]],1).masked_fill(mute[:,None,None],0)
            elif name=='taste':
                val=T.cat([self.obj[p,3:11]*self.obj[p,:1],T.stack([self.plant[p],self.moist[p],
                    self.seed[p],self.temp[p],self.wet[p],self.height[p].abs()*.2,
                    self.obj[p,2],self.chem[p[ix]].mean(1).masked_fill(mute,0)],1)],1)
            elif name=='touch':
                near=self.near(p[:,None],h[:,None]+T.arange(8,device=self.d))
                val=T.cat([self.wall[near],self.occ[near]>=0,self.obj[near,0],
                    self.hand[:,:,0],self.hand[:,:,1],self.hand[:,:,12],
                    self.pressure[:,None],self.wet[p,None]],1)
            elif name=='inside':
                val=T.cat([T.stack([self.body,self.water,self.hp,self.age/self.c.lifespan,
                    self.temp[p],self.phase,self.pressure,self.acc],1),self.hand[:,:,2],
                    self.hand[:,:,11],self.hand[:,:,14],self.hand[:,:,15]],1)
            elif name=='pose':
                val=T.cat([self.joints.flatten(1),self.eye,self.a[:,:3],self.a[:,3:11],
                           self.a[:,11:14]],1)
            self.x[:,sl]=val.flatten(1).clamp(-2,2)*self.input_bank[self.morph,sl]

    def linear(self,W,x):
        return T.bmm(W,T.cat([x,T.ones_like(x[:,:1])],1).unsqueeze(2)).squeeze(2)
    def think(self):
        g=self.genome
        # Independent stride-4 convolution, NHWC patches
        patches=self.x[:,:3072].reshape(-1,8,4,8,4,3).transpose(2,3).reshape(-1,64,48)
        kernel=g[:,:392].view(-1,8,49)
        conv=(T.bmm(patches,kernel[:,:,:48].transpose(1,2))+kernel[:,None,:,48]).tanh()
        merged=T.cat([conv.flatten(1),self.x[:,3072:]],1)
        quant=self.fast and self.fast.quant
        fused=self.fast.linear(merged,88,0,0) if quant else self.linear(g[:,392:70880].view(-1,88,801),merged)
        self.features=extensions.sense(self,fused).tanh()
        self.refresh=False
        w=g[:,70880:-5635].view(-1,144,137)
        x=T.cat([self.features,self.hidden],1)
        z,r=(self.fast.linear(x,96,88,17600) if quant else self.linear(w[:,:96],x)).sigmoid().chunk(2,1)
        x=T.cat([self.features,self.hidden*r],1)
        q=(self.fast.linear(x,48,184,20864) if quant else self.linear(w[:,96:],x)).tanh()
        self.hidden=T.lerp(self.hidden,q,z)*self.alive[:,None]
        y=self.linear(self.head,self.hidden)
        mask=self.output_bank[self.morph]*self.alive[:,None]
        self.eps=self.normal(self.n,114)*mask
        self.a=(y[:,:114]+self.c.noise*self.eps).tanh()*mask
        self.voice_mu=y[:,25:89]
        self.gate_eps=self.normal(self.n)*self.alive
        self.gate_mu=(self.gate_head[:,:48]*self.hidden).sum(1)+self.gate_head[:,48]
        self.gate=(self.gate_mu+self.c.gate_noise*self.gate_eps).tanh().relu()*self.alive
        voice=(self.voice_mu+self.c.voice_noise*self.eps[:,25:89]).tanh()*mask[:,25:89]*self.gate[:,None]
        self.a[:,25:89]=voice
        power=voice.relu()
        self.voice_cost=.004*power.mean(1)+.002*power.square().mean(1)
        self.eps[:,25:89]*=self.c.noise/self.c.voice_noise
        self.pred=y[:,114]
        extensions.decide(self)

