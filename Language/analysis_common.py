from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import numpy as np,json,csv
root=Path(__file__).resolve().parent
obs=root/'observed'
der=root/'derived'
results=root/'results'
results.mkdir(exist_ok=True)
def readlines(p):
    with p.open() as f:
        for l in f:
            if l.endswith('\n') and l.strip():yield json.loads(l)
def frames():
    return sorted(der.glob('m?????.npz'))
def files(letter):
    for p in frames():
        p=p.with_name(letter+p.name[1:])
        if p.exists():yield p
def stack(letter,keys):
    res={k:[] for k in keys}
    for f in files(letter):
        with np.load(f) as z:
            for k in keys:res[k].append(z[k])
    for k in keys:res[k]=np.concatenate(res[k])
    return res
def origins():
    ev=[root.parent/'Pressure'/'stress'/'events.jsonl',obs/'events.jsonl']
    line=np.arange(1500000,dtype=np.int32)
    for p in ev:
        for e in readlines(p):
            if e[0]=='birth':line[e[2]]=line[e[3]]
    return line
def write(name,rows):
    with (results/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def save(name,stats):
    (results/(name+'.json')).write_text(json.dumps(stats,indent=2,default=lambda x:x.item(),allow_nan=False))
def stats(name):return json.loads((results/(name+'.json')).read_text())
def table_data(name):
    with (results/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

