"""Speaker-independent, later-in-time testing of spectral signatures.
Distinguishing ancestry cannot establish dialect or learning."""
from analysis_common import *
a=stack('p',['uid','v','t','ctx','chem','gen'])
origin=origins()
cut=12000+(int(frames()[-1].stem[1:])+50-12000)*2//3
uid=a['uid']
ids,ix,ct=np.unique(uid,return_inverse=True,return_counts=True)
ix=ix.flatten()
k=np.lexsort((a['t'],uid))
start=np.cumsum(ct)-ct
n=24
take=np.where(ct>=n)[0]
i=k[start[take,None]+np.arange(n)]
fam=origin[ids[take]]
major=(fam==8223)|(fam==928)
t0=a['t'][i[:,0]];t1=a['t'][i[:,-1]]
train=(t1<cut)&major;test=(t0>=cut)&major
def unit(x):return x/x.sum(1,keepdims=True).clip(.0001)
def classify(x):
    # Each speaker has equal weight irrespective of lifetime.
    center=np.stack([x[train&(fam==g)].mean(0) for g in [928,8223]])
    d=np.sum((x[:,None,:]-center[None])**2,2)
    pred=d.argmin(1)
    acc=[float((pred[test&(fam==g)]==z).mean()) for z,g in enumerate([928,8223])]
    return dict(balanced=float(np.mean(acc)),acc=acc,peaks=(np.argsort(-center,axis=1)[:,:5]+1).tolist(),mean=center.tolist())
v=a['v'][i].astype('f4')
res=dict(train=[int((train&(fam==g)).sum()) for g in [928,8223]],test=[int((test&(fam==g)).sum()) for g in [928,8223]],
        single=classify(unit(v[:,0])),multi=classify(unit(v.mean(1))),intensity=classify(v.mean((1,2))[:,None]),
        chemical=classify(unit(a['chem'][i].mean(1))))
print(res['train'],res['test'],[res[k]['balanced'] for k in ['single','multi','intensity','chemical']])
save('classification',res)

