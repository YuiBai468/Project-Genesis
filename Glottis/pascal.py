"""NVRTC + CUDA driver API, operating on PyTorch's current stream. No compiler install."""
import ctypes as C
from pathlib import Path
import torch as T
from functools import lru_cache

def check(rc):
    if rc:raise RuntimeError(f'CUDA API returned {rc}')

class Module:
    def __init__(self):
        lib=Path(T.__file__).parent/'lib'
        rt=C.CDLL(str(next(p for p in lib.glob('nvrtc64_*.dll') if '.alt.' not in p.name)))
        self.driver=d=C.WinDLL('nvcuda.dll')
        src=Path(__file__).with_suffix('.cu').read_text(encoding='utf-8-sig').encode()
        p=C.c_void_p()
        check(rt.nvrtcCreateProgram(C.byref(p),src,b'pascal.cu',0,None,None))
        try:
            opts=(C.c_char_p*2)(b'--gpu-architecture=sm_61',b'--fmad=false')
            if rt.nvrtcCompileProgram(p,2,opts):
                n=C.c_size_t();check(rt.nvrtcGetProgramLogSize(p,C.byref(n)))
                buf=C.create_string_buffer(n.value);rt.nvrtcGetProgramLog(p,buf)
                raise RuntimeError(buf.value.decode())
            n=C.c_size_t();check(rt.nvrtcGetCUBINSize(p,C.byref(n)))
            data=C.create_string_buffer(n.value);check(rt.nvrtcGetCUBIN(p,data))
            self.mod=C.c_void_p()
            check(d.cuModuleLoadData(C.byref(self.mod),data))
        finally:rt.nvrtcDestroyProgram(C.byref(p))
        self.fn={}
    def call(self,name,n,*args,ny=1,threads=256):
        if name not in self.fn:
            fn=C.c_void_p()
            check(self.driver.cuModuleGetFunction(C.byref(fn),self.mod,name.encode()))
            self.fn[name]=fn
        values=[C.c_void_p(v.data_ptr()) if isinstance(v,T.Tensor) else
                C.c_float(v) if isinstance(v,float) else C.c_int(v) for v in args]
        argv=(C.c_void_p*len(args))(*(C.addressof(v) for v in values))
        stream=C.c_void_p(T.cuda.current_stream().cuda_stream)
        check(self.driver.cuLaunchKernel(self.fn[name],(n+threads-1)//threads,ny,1,threads,1,1,0,stream,argv,None))

@lru_cache(None)
def module(device):
    if T.cuda.get_device_capability(device)!=(6,1):
        raise RuntimeError('This backend targets compute capability 6.1. Use backend=torch elsewhere.')
    return Module()

class Fast:
    def __init__(self,w):
        self.d=w.d
        if w.n>20000 or w.m>10000000:raise ValueError('P40 backend size limit')
        self.quant=w.c.backend=='q8'
        with T.cuda.device(self.d):
            self.mod=module(T.cuda.current_device())
            if self.quant:
                self.w=T.empty(w.n,22496,device=self.d,dtype=T.int32)
                self.s=T.empty(w.n,232,device=self.d)
                self.b=T.empty_like(self.s)
                self.refresh(w,w.i)
    def call(self,*a,**kw):
        with T.cuda.device(self.d):self.mod.call(*a,**kw)
    def refresh(self,w,ids):
        if not self.quant or not len(ids):return
        for rows,cols,start,offset in [(88,800,392,0),(144,136,70880,88)]:
            self.call('weights',len(ids)*rows*32,w.genome,ids.contiguous(),self.w,self.s,self.b,
                      len(ids),rows,cols,start,offset)
    def linear(self,x,rows,offset,base):
        n,cols=x.shape
        packed=T.empty(n,cols//4,device=self.d,dtype=T.int32)
        scale=T.empty(n,device=self.d)
        result=T.empty(n,rows,device=self.d)
        self.call('pack',128*n,x.contiguous(),packed,scale,cols,threads=128)
        self.call('dot',n*256,self.w,self.s,self.b,packed,scale,result,rows,cols//4,offset,base,ny=rows//8)
        return result
    def camera(self,w,h):
        look=(h+w.eye[:,0].round().long())%8
        self.call('rays',w.n*32,w.rgb(),w.pos,look,w.eye,w.rays,w.wall,w.occ,
                  w.pixel_bank,w.morph,w.input_bank,w.x,w.s,w.n)
    def fields(self,w,src,forward):
        k=T.arange(4,device=w.d)
        gain=.56+.4*((forward[w.adj]-2*k-4)*T.pi/4).cos()
        audio=T.empty_like(w.sound);odor=T.empty_like(w.chem)
        self.call('fields',w.m*64,src,w.sound,w.chem,w.adj,gain,w.wall,audio,odor,w.m)
        w.sound,w.chem=audio,odor
    def learn(self,w,f,td,dead):
        self.call('update',w.head.numel(),w.head,w.trace,f,getattr(w,'prev_f',f),td,
                  (w.reward-w.pred)*dead,w.eps,float(w.c.lr),1./w.c.noise,int(w.deciding),w.n)

def setup(w):
    if w.c.backend not in ('torch','fast','q8'):raise ValueError('unknown backend')
    w.fast=None if w.c.backend=='torch' else Fast(w)

