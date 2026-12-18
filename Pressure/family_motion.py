"""Retrospective comparison of surviving founder lineages and displacement."""
from measure import *
T=json.loads((root/'check.json').read_text())['through']
counts=np.genfromtxt(root/'lineages.csv',delimiter=',',skip_header=1,dtype=int)
def run(folder,label,k):
    best=counts[counts[:,k].argsort()[::-1][:12],0]
    top=8223  # chosen after inspecting t=6600, applied to both trajectories
    best=np.unique(np.r_[best,top])
    line=np.arange(10001+int(sum(1 for e in lines(folder/'events.jsonl') if e[0]=='birth' and e[1]<=T)))
    for e in lines(folder/'events.jsonl'):
        if e[1]>T:break
        if e[0]=='birth':line[e[2]]=line[e[3]]
    assert len(line)>10001
    rows=[];disps=[]
    prev=None
    for t in range(0,T+1,100):
        x=np.load(folder/f's{t:05}.npy')
        ids=x[:,0].astype(int);p=x[:,4].astype(int);g=line[ids]
        if prev is None:prev=ids,p;continue
        uid,op=prev
        _,i,j=np.intersect1d(uid,ids,return_indices=True,assume_unique=True)
        dx=(p[j]%384-op[i]%384+192)%384-192
        dy=(p[j]//384-op[i]//384+192)%384-192
        dist=np.hypot(dx,dy)
        vals=np.bincount(g,minlength=10001)
        for f in list(best)+[0,-1]:
            member=g==f if f>0 else (g!=top if f==0 else g>0)
            alive=member&(x[:,2]>0)
            d=dist[member[j]]
            rows.append(dict(group=label,t=t,origin=f,live=int(member.sum()),matched=len(d),distance=avg(d),distsum=float(d.sum()),far=int((d>=12).sum()),
                eat=avg(x[alive,17]),drink=avg(x[alive,18]),turn=avg(abs(x[alive,16])),motion=avg(np.linalg.norm(x[alive,14:16],axis=1))))
        disps.append(dict(group=label,t=t,leader=int(vals.argmax()),leader_n=int(vals.max()),tracked=int(top),top_n=int(vals[top]),shares=ratio(vals[top],len(ids)),
            avgDist=avg(dist),topDist=avg(dist[g[j]==top]),restDist=avg(dist[g[j]!=top]),topKept=int((g[j]==top).sum()),totalKept=len(j)))
        prev=ids,p
    print(label,'tracked',top)
    for start,end in [(0,min(T,2000)),(T-2000,T),(0,T)]:
        print(start,end,'distance pooled')
        for name in [top,0,-1]:
            r=[q for q in rows if start<q['t']<=end and q['origin']==name]
            print(name,sum(q['matched'] for q in r),round(ratio(sum(q['distsum'] for q in r),sum(q['matched'] for q in r)),2))
    return rows,disps
a,b=run(low,'baseline',1)
c,d=run(high,'stress',2)
save('family.csv',a+c);save('distance.csv',b+d)

