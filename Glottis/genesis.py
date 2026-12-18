"""Command-line runner and loopback laboratory server."""
import argparse, time, datetime, os, threading, subprocess, traceback, json, webbrowser
from pathlib import Path
from dataclasses import asdict
from flask import Flask,request,jsonify,send_file,abort
from engine import World, Config, T, P, configure
from extensions import REGISTRY
from observe import Observer,raster,extract
ROOT=Path(__file__).resolve().parent
app=Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=65536,TRUSTED_HOSTS=['localhost','127.0.0.1'])
lock=threading.Lock()
gpu={}
def hardware():
    while True:
        try:
            items=subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu',
                '--format=csv,noheader,nounits'],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=4).decode().splitlines()
            i=T.device(lab.w.d).index or 0
            gpu.update(dict(zip(['name','util','used','total','temp'],items[i].split(', '))))
        except Exception:pass
        time.sleep(3)

class Lab:
    def __init__(self,w,folder,args):
        self.w=w
        self.args=args
        self.o=Observer(folder)
        self.o.log('settings',dict(t=w.t,config=asdict(w.c),resume=args.resume))
        if args.resume:
            events=Path(args.resume).parent/'events.jsonl'
            if events.exists():
                with events.open() as f:
                    for line in f:
                        e=json.loads(line)
                        if e[0]=='birth' and e[1]<=w.t:self.o.pedigree[e[2]]=e[3:]
        self.o.sample(w)
        self.running=False
        self.rate=0
        self.speed=0
        self.start=time.perf_counter()
        self.count=0
        self.error=''
        self.last_save=''
        self.frames=sorted(folder.glob('f*.png'))
        self.alive=bool(w.alive.any())
    def save(self):
        self.w.save(self.o.path/'state.pt')
        self.last_save=str(self.w.t)
    def advance(self):
        if not self.alive:
            self.running=False
            return
        w=self.w
        w.step()
        self.o.record(w)
        self.alive=bool(w.alive.any())
        if not self.alive and self.o.history[-1]["t"]!=w.t:self.o.sample(w)
        if self.args.record and w.t%self.args.record==0:
            import base64
            path=self.o.path/f'f{w.t:012d}.png'
            path.write_bytes(base64.b64decode(raster(w)))
            self.frames.append(path)
        if self.args.save_every and w.t%self.args.save_every==0:self.save()
        self.count+=1
        elapsed=time.perf_counter()-self.start
        if elapsed>=1:
            self.speed=self.count/elapsed
            self.count=0;self.start=time.perf_counter()
    def loop(self):
        while True:
            t=time.perf_counter()
            try:
                with lock:
                    if self.running:self.advance()
            except Exception:
                self.running=False; self.error=traceback.format_exc();print(self.error)
            time.sleep(max(.001,(1/self.rate if self.rate else 0)-(time.perf_counter()-t)) if self.running else .03)

@app.get('/')
def home():return send_file(ROOT/'index.html')
@app.get('/export/<name>')
def export(name):
    if name not in ['metrics','events','panel','settings','relations']:abort(404)
    p=lab.o.path/(name+'.jsonl')
    if not p.exists():return '尚无记录',404
    return send_file(p,as_attachment=True)
@app.get('/frame/<int:i>')
def replay(i):
    if i>=len(lab.frames):abort(404)
    return send_file(lab.frames[i])
@app.post('/control')
def control():
    global lab
    if request.headers.get('X-Genesis')!='1':abort(403)
    b=request.get_json()
    with lock:
        w=lab.w
        cmd=b['cmd']
        if cmd=='toggle':
            lab.running=not lab.running;lab.start=time.perf_counter();lab.count=0
        elif cmd=='step':lab.running=False;lab.advance()
        elif cmd=='save':lab.save()
        elif cmd=='restore':
            path=lab.o.path/'state.pt'
            if not path.exists():return '本次实验还没有存档',400
            lab.running=False
            nxt=World.load(path)
            args=argparse.Namespace(**vars(lab.args))
            args.resume=str(path)
            old=lab
            lab=Lab(nxt,new_folder(args),args)
            lab.o.pedigree={k:v for k,v in old.o.pedigree.items() if k<=nxt.seq}
        elif cmd=='rate':lab.rate=max(0,min(float(b['value']),100))
        elif cmd=='isolate':
            if not (w.alive&(w.uid==int(b['uid']))).any():return '个体已不存活',400
            lab.running=False
            lab.save()
            w.isolate_one(int(b['uid']))
            lab.o.log('settings',dict(t=w.t,isolate=w.c.isolate))
            lab.o.sample(w)
        elif cmd=='set':
            c=w.c
            c.block=bool(b['block']);c.shuffle=bool(b['shuffle'])
            c.climate=max(-1,min(1,float(b['climate'])))
            c.growth=max(0,min(.1,float(b['growth'])))
            c.disabled=b['disabled']
            configure(w)
            lab.o.log('settings',dict(t=w.t,config=asdict(c)))
        else:abort(400)
    return 'OK'
@app.get('/state')
def state():
    with lock:
        w=lab.w; o=lab.o
        uid=int(request.args.get('uid',0))
        idx=w.i[w.alive]
        if uid==0 and len(idx):uid=int(w.uid[idx[0]])
        return jsonify(t=w.t,n=len(idx),s=w.s,params=P+49+sum(88*REGISTRY[k][0]+49*REGISTRY[k][1] for k in w.c.extras),config=asdict(w.c),gpu=gpu,
            speed=lab.speed if lab.running else 0,running=lab.running,error=lab.error,
            save=lab.last_save,path=str(o.path),frames=len(lab.frames),links=o.link,
            image=raster(w,request.args.get('layer','world')),history=list(o.history),
            agents=T.stack([w.pos[idx],w.uid[idx]],1).tolist(),focus=extract(w,uid),tree=o.tree(w,uid))
def new_folder(args):
    return Path(args.out).resolve()/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
def main():
    global lab
    p=argparse.ArgumentParser()
    p.add_argument('--config',default=str(ROOT/'stress.json'))
    p.add_argument('--resume')
    p.add_argument('--out',default=str(ROOT/'runs'))
    p.add_argument('--headless',action='store_true')
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--save-every',type=int,default=0)
    p.add_argument('--record',type=int,default=None)
    p.add_argument('--port',type=int,default=8756)
    p.add_argument('--open',action='store_true')
    p.add_argument('--override',default='{}')
    args=p.parse_args()
    if args.headless:
        import signal
        stop=[False]
        signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
    if args.record is None:args.record=0 if args.headless else 25
    if args.resume:
        edits=json.loads(args.override)
        w=World.load(args.resume,edits.pop('backend',None))
        if edits.keys()-{'profiles','disabled','block','shuffle','climate','growth','periods','decision','sample','panel','extras'}:p.error('Invalid resume override')
        if edits:
            for k,v in edits.items():setattr(w.c,k,v)
            assert min(w.c.sample,w.c.decision)>0
            configure(w)
    else:
        values=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
        values.update(json.loads(args.override))
        w=World(Config(**values))
    lab=Lab(w,new_folder(args),args)
    print('Genesis',P+49,lab.o.path,flush=True)
    if args.headless:
        start=w.t
        try:
            while not stop[0] and lab.alive and (not args.steps or w.t-start<args.steps):
                lab.advance()
                if w.t%100==0:print(w.t,lab.speed,'steps/s',w.births,w.deaths,flush=True)
        except KeyboardInterrupt:print('Interrupted')
        if lab.o.history[-1]['t']!=w.t:lab.o.sample(w)
        lab.save()
        print(lab.o.history[-1],flush=True)
    else:
        threading.Thread(target=lab.loop,daemon=True).start()
        if w.d.startswith('cuda'):threading.Thread(target=hardware,daemon=True).start()
        if args.open:threading.Timer(1,lambda:webbrowser.open(f'http://127.0.0.1:{args.port}')).start()
        app.run(host='127.0.0.1',port=args.port,threaded=True,use_reloader=False)
if __name__=='__main__':main()

