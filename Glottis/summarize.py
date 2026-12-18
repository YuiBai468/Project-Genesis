import numpy as np,json,csv
from pathlib import Path
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def series():
    z=[]
    for p in sorted((root/'tables').glob('*.json')):
        f=root/'intact'/p.name
        if not f.exists():break
        a=read(p);b=read(f)
        for key in ['windows','ab','aba','gap','overlap','loudab','loudaba']:assert a[key]==b[key]
        z.append(a|b)
    return z
def stats(rows):
    def s(k):return sum(r.get(k,0) for r in rows)
    n=s('n')
    d=dict(start=rows[0]['t'],end=rows[-1]['t']+100,n=n,meanPop=n/(100*len(rows)))
    for k in ['closed','muClosed','geneClosed','quiet','power','cost','drift']:d[k]=s(k)/n
    d.update(full=s('full100'),silent100=s('quiet100')/max(1,s('full100')),voice100=s('talk100')/max(1,s('full100')),birthClosed=s('birthGate')/s('birthN') if s('birthN') else None)
    for k in ['0','16','64','256']:
        for h in ['mu','gene']:d[h+k]=s(h+k)/s('age'+k) if s('age'+k) else None
    for k in ['windows','bothSwitch','routes','active','strong','silent']:d[k]=s(k)
    for p in ['','loud','soft']:
        for k in ['ab','aba','gap','overlap']:
            a=p+k
            d[a]=int(s(a));d[a+'Base']=s(a+'Base')
            d[a+'Rel']=s(a)/s(a+'Base')-1 if s(a+'Base') else None
    for p in ['active','strong']:
        for key in ['cut','shuffle','swap']:
            for k in ['Up','Down','Mu','Abs']:d[p+key+k]=s(p+key+k)
    return d
def write(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':
    raw=series();rows=[stats(raw[i:i+50]) for i in range(0,len(raw),50)]
    for r in rows:
        print(' '.join(f'{k}={r[k]:.5g}' for k in 'end n closed geneClosed muClosed silent100 power windows abRel abaRel active activecutUp activecutDown'.split() if r[k]!=None))
    write('periods',rows);write('timeline',[stats([r]) for r in raw])

