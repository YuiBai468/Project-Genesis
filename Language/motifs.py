from analysis_common import *
import base64
def main():
    # Consistent analysis cohort: all UID 7 mod 29. Never condition on their calls.
    panel=stack('p',['t','uid','age','v','ctx','gen','hearing'])
    sp=panel.pop('uid')
    order=np.lexsort((panel['t'],sp))
    sp=sp[order];v=panel.pop('v')[order]
    t=panel.pop('t')[order]
    ids,first,size=np.unique(sp,return_index=True,return_counts=True)
    assert ((np.diff(sp)!=0)|(np.diff(t)==1)).all()
    mask=np.diff(sp)==0
    trig=mask[:-1]&mask[1:]
    key=origins()
    peak=v.argmax(1).astype(np.int32)
    # Ties broken by first index. Also test a continuous spectral autocorrelation.
    def summarize(a):
        two=(a[:-1]==a[1:])
        return [float(two[mask].mean()),float((two[:-1]&two[1:])[trig].mean()),
                float(((a[:-2]==a[2:])&~two[:-1])[trig].mean())]
    obsvals=summarize(peak)
    rng=np.random.default_rng(219)
    def shuffle_idx():
        # C random.permuted shuffles unequal-sized runs in batches by length
        idx=np.arange(len(sp),dtype='i4')
        for n in np.unique(size):
            if n<2:continue
            rows=first[size==n,None]+np.arange(n)[None,:]
            idx[rows]=rng.permuted(rows,axis=1)
        return idx
    null=[];idx=None
    for _ in range(24):
        idx=shuffle_idx()
        null.append(summarize(peak[idx]))
    assert np.all(sp[idx]==sp)
    mot=[]
    for j,name in enumerate(['AA','AAA','ABA']):
        vals=np.array(null)[:,j]
        mot.append(dict(pattern=name,actual=obsvals[j],mean=float(vals.mean()),minimum=float(vals.min()),maximum=float(vals.max()),opportunities=int(mask.sum() if not j else trig.sum())))
    write('motifs',mot)
    # High-dimensional within-vocalization similarity and sequence repetition.
    f=v.astype('f4')/255
    f/=np.linalg.norm(f,axis=1,keepdims=True).clip(.001)
    steps=[]
    ix=np.arange(len(sp))
    for k in [1,2,3,4,8,16,32,64]:
        u=ix[:-k][sp[:-k]==sp[k:]][::4]
        def cos(p,q):
            return float(np.einsum('ij,ij->i',f[p],f[q]).mean())
        steps.append(dict(lag=k,samples=len(u),cosine=cos(u,u+k),null=cos(idx[u],idx[u+k])))
    write('lag',steps)
    del f
    # Determine if channel preferences generalize between family members.
    byfamily=[]
    clan=key[ids];end=frames()[-1];cut=12000+(int(end.stem[1:])+50-12000)*2//3
    meanv=np.add.reduceat(v,first,axis=0,dtype='f4')/size[:,None]
    for fam in np.unique(clan):
        select=clan==fam
        statsrow=dict(family=fam,individuals=int(select.sum()),frames=int(size[select].sum()))
        ranks=meanv[select].mean(0).argsort()[::-1][:5]
        statsrow.update({f'peak{j+1}':int(q)+1 for j,q in enumerate(ranks)})
        byfamily.append(statsrow)
    write('families',byfamily)
    libs=[]
    # fixed exemplars chosen by minimum UID after time threshold, no selection on audio
    for epoch in range(12000,int(t.max()+1),1000):
        for fam in np.unique(clan):
            ok=np.where((clan==fam)&(t[first]>=epoch)&(t[first]<epoch+1000)&(size>=96))[0]
            if not len(ok):continue
            i=ok[0];s=np.arange(first[i],first[i]+96)
            libs.append(dict(uid=int(ids[i]),family=int(fam),start=int(t[first[i]]),gen=int(panel['gen'][order[first[i]]]),
               spectrum=base64.b64encode(v[s].tobytes()).decode(),ctx=panel['ctx'][order[s]][:,[1,2,4,5,13,14]].astype('f4').round(4).tolist(),
               hearing=panel['hearing'][order[s]].astype('f4').round(4).tolist()))
    save('clips',libs)
    result=dict(uid=len(ids),frames=len(t),nvoice=int(np.unique(peak).size),examples=len(libs),topPeak=int(np.bincount(peak).argmax())+1,
                firstSplit=cut)
    print(result,mot,steps[:2],flush=True);save('cohort',result)
if __name__=='__main__':main()

