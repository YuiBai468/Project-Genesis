"""Equal definitions for the historical and pressure snapshots, no policy intervention."""
from measure import *
def analyse(folder,label,T):
    result=[]
    ishigh=folder==high
    for t in range(0,T,100):
        x=np.load(folder/f's{t:05}.npy');y=np.load(folder/f's{t+100:05}.npy')
        uid,p=x[:,0].astype(int),x[:,4].astype(int)
        nid,q=y[:,0].astype(int),y[:,4].astype(int)
        _,i,j=np.intersect1d(uid,nid,return_indices=True,assume_unique=True)
        retained=np.zeros(len(x),bool);retained[i]=True
        fresh=np.ones(len(y),bool);fresh[j]=False
        rain0=rain(p,t)
        # Equal-sized rank groups defined separately in each snapshot.
        groups=np.array_split(np.argsort(rain0),4)
        dry,wet=groups[0],groups[-1]
        px,py=p[i]%384,p[i]//384
        dx=(q[j]%384-px+192)%384-192;dy=(q[j]//384-py+192)%384-192
        actual=rain(q[j],t)-rain(p[i],t)
        mirrored=rain(((py-dy)%384)*384+(px-dx)%384,t)-rain(p[i],t)
        distance=np.hypot(dx,dy)
        alive=x[:,2]>0
        nz=(x[i,2]>0)
        birth=21 if ishigh else 23
        ref=rain(q[j],t+100)
        perf=dict(group=label,t=t,people=len(x),shared=len(i),dN=len(dry),wN=len(wet),dKeep=int(retained[dry].sum()),wKeep=int(retained[wet].sum()),
            dryR=avg(rain0[dry]),wetR=avg(rain0[wet]),ageDry=avg(x[dry,2]),ageWet=avg(x[wet,2]),
            lifeDry=avg(x[dry,7]),lifeWet=avg(x[wet,7]),
            drinkDry=avg(x[dry,18]),drinkWet=avg(x[wet,18]),
            actual=avg(actual),mirrored=avg(mirrored),forward=avg(actual-mirrored),
            longJump=avg(distance>=12),holdingStart=avg(x[:,12]>0),holdingSurvivors=avg(x[i,12]>0),
            persistent=ratio(((x[i,12]>0)&(y[j,12]>0)).sum(),(x[i,12]>0).sum()),
            repeat=avg((x[i[nz],birth]>.22)==(y[j[nz],birth]>.22)),
            newlySeen=len(q)-len(j),newWet=avg(rain(q[fresh],t+100)),persistWet=avg(ref))
        result.append(perf)
    return result
if __name__=='__main__':
    last=json.loads((root/'check.json').read_text())['through']
    combined=[]
    for f,label in ((low,'baseline'),(high,'stress')):
        a=analyse(f,label,last);combined.extend(a)
        print(label,'dry/wet survival',*[sum(s[k+'Keep'] for s in a)/sum(s[k+'N'] for s in a) for k in ['d','w']])
        for k in ['actual','mirrored','forward','longJump','persistent','repeat']:
            print(k,np.nanmean([r[k] for r in a]))
    save('behavior.csv',combined)

