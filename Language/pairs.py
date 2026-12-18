"""Communication channel tests. Linear information probes run after simulation only."""
from analysis_common import *
# Hold out later, previously unheard speakers and receivers (both IDs new).
def ridge(x,y,u,v):
    x=x.astype('f8');y=y.astype('f8')
    center=x.mean(0);scale=x.std(0).clip(.0001)
    x=(x-center)/scale
    B=np.linalg.solve(x.T@x+len(x)*.01*np.eye(x.shape[1]),x.T@(y-y.mean(0)))
    p=((u-center)/scale)@B+y.mean(0)
    return p,1-((p-v)**2).mean(0)/v.var(0).clip(1.e-10)
def unit(x):
    f=x.astype('f4')
    return f/f.sum(1,keepdims=True).clip(.0001)
def m(x):return float(np.mean(x,dtype='f8'))
def r2(x):
    return [round(float(v),7) for v in x]
def main():
    line=origins()
    keys='t who ctx v old valid sender receiver ear acts vocal_mae motor_mae change_peak vocal_sum other answer'.split()
    a=stack('q',keys)
    t=a['t'];who=a['who'];n=len(t)
    end=frames()[-1];end=int(end.stem[1:])+50
    split=12000+int((end-12000)*2/3)
    # ID-independent train/test cut, with guard band.
    train=(t<split)&a['valid']
    seen=np.unique(who[train,:2])
    test=(t>=split)&a['valid']&~np.isin(who[:,:2],seen).any(1)
    assert np.all(who[:,1]!=who[:,0])
    print('pairs train/test',n,train.sum(),test.sum(),flush=True)
    delta=a['acts'][:,1:]-a['acts'][:,:1]
    g=a['ctx'][:,8:].max(1);send=line[who[:,1]];recv=line[who[:,0]]
    out=[]
    for q,idx in [('all',np.ones(n,bool)),('unseen',test),('same',send==recv),('cross',send!=recv)]:
        if not idx.any():continue
        for j,name in enumerate(['remove','permute','swap']):
            ma=a['motor_mae'][idx,j]
            out.append(dict(scope=q,type=name,n=int(idx.sum()),motion=m(ma),median=np.median(ma),p90=np.quantile(ma,.9),
                voice=m(a['vocal_mae'][idx,j]),peak=m(a['change_peak'][idx,j]),eat=m(np.abs(delta[idx,j,3])),
                drink=m(np.abs(delta[idx,j,4])),birth=m(np.abs(delta[idx,j,5])),turn=m(np.abs(delta[idx,j,2])),
                eatDirection=m(delta[idx,j,3]),voiceDirection=m(a['vocal_sum'][idx,j])))
    write('intervention',out)
    ctx=a['ctx'];v=a['v'].astype('f4');old=a.pop('old').astype('f4')/255
    # Prediction targets are directly measured sender states. Receiver conditions are separate regressors.
    c=a['receiver'].astype('f4')
    y=ctx[:,:4].astype('f8')
    factors=np.column_stack([send==8223,send==966,recv==8223,recv==966,who[:,4:6],ctx[:,4:],a['ear'],
                              c[:,6:10],np.sin(t*np.pi/160),np.cos(t*np.pi/160),
                              np.sin(t*np.pi/800),np.cos(t*np.pi/800),v.mean(1),v.std(1),old.mean(2)])
    # Same mean intensity. Predict using full spectrum, four-frame average, then temporal contrasts.
    x0=unit(v)
    x1=unit(old[:,0]);x2=unit(old[:,1]);x3=unit(old[:,2])
    avg=(x0+x1+x2+x3)*.25
    # Cap training cost using a fixed uniform subsample.
    rng=np.random.default_rng(1913)
    tr=np.where(train)[0];ts=np.where(test)[0]
    if len(tr)>80000:tr=rng.choice(tr,80000,replace=False)
    predictors=[
        ('base',[factors]),('single',[factors,x0]),('four',[factors,avg]),
        ('ordered',[factors,avg,x0-x1,x1-x2,x2-x3])]
    def combine(xs,i):return np.column_stack([x[i] for x in xs])
    scores={};preds={}
    for name,xs in predictors:
        preds[name],scores[name]=ridge(combine(xs,tr),y[tr],combine(xs,ts),y[ts])
        print(name,r2(scores[name]),flush=True)
    # Same-speaker circular mismatch on held-out episodes, >=3 observations per speaker.
    order=np.argsort(who[ts,1],kind='stable')
    unique,start,sz=np.unique(who[ts[order],1],return_index=True,return_counts=True)
    ii=np.repeat(start,sz);nn=np.repeat(sz,sz)
    ok=nn>=3
    i=order[ok];u=ts[i]
    j=order[ii[ok]+(np.arange(len(order))[ok]-ii[ok]+nn[ok]//2)%nn[ok]]
    assert np.all(who[u,1]==who[ts[j],1])
    donor=ts[j]
    xtr=combine([factors,avg],tr)
    # Match spectrum to a different time for same speaker, keeping controls at real values.
    ps,ss=ridge(xtr,y[tr],np.column_stack([factors[u],avg[donor]]),y[u])
    sr=1-((preds['four'][i]-y[u])**2).mean(0)/y[u].var(0)
    block=[]
    for a0 in range(split,end,400):
        ix=(t[ts]>=a0)&(t[ts]<a0+400)
        if ix.sum()<100:continue
        for k in ['single','four','ordered']:
            loss=((preds['base'][ix]-y[ts[ix]])**2-(preds[k][ix]-y[ts[ix]])**2).mean(0)/y[ts].var(0)
            block.append(dict(start=a0,model=k,n=ix.sum(),energy=loss[0],water=loss[1],plant=loss[2],moist=loss[3]))
    write('blocks',block)
    # Does the true voice make the receiver's response convey the sender's state better than a swapped voice?
    b=factors.copy()
    actions=a['acts']
    ascores={}
    for j,name in enumerate(['actual','remove','permute','swap']):
        x=np.column_stack([b,actions[:,j]])
        _,val=ridge(x[tr],y[tr],x[ts],y[ts])
        ascores[name]=r2(val)
    labels=['energy','water','plant','moist']
    reg=[]
    for k,key in enumerate(labels):
        reg.append(dict(target=key,**{name:val[k] for name,val in scores.items()},
            delta4=scores['four'][k]-scores['base'][k],orderGain=scores['ordered'][k]-scores['four'][k],
            sameSpeakerActual=sr[k],sameSpeakerMismatch=ss[k],reply=ascores['actual'][k],replySwap=ascores['swap'][k]))
    write('decoding',reg)
    # The dominant frequency of a reply can agree for reasons independent of interaction.
    freq=v.argmax(1);ans=a['answer'].argmax(1)
    sync=m(freq==ans)
    base=[]
    for shift in [1,3,5,7,11,17,23,31,37,43]:
        # cyclic shifts within sampling moment and ordered family combination
        key=t.astype('i8')*100000000+send.astype('i8')*10000+recv
        order=np.argsort(key,kind='stable');k=key[order]
        _,idx,sz=np.unique(k,return_index=True,return_counts=True)
        jj=np.repeat(idx,sz);ll=np.repeat(sz,sz)
        aidx=jj+(np.arange(len(k))-jj+shift)%ll
        base.append(m(freq[order[aidx]]==ans[order]))
    z=dict(n=n,split=split,training=len(tr),testing=len(ts),speakers=len(np.unique(who[:,1])),listeners=len(np.unique(who[:,0])),
        test_speakers=len(np.unique(who[ts,1])),test_listeners=len(np.unique(who[ts,0])),mismatched=len(i),repeatSpeakers=int((sz>=3).sum()),
        sync=sync,baseline=base,actual=r2(sr),wrong=r2(ss),action=ascores,
        maxError=float(np.abs(a['other'].astype('f4').sum(1)-v.sum(1)).max()),cross=int((send!=recv).sum()))
    z['repeatSpeakers']=len(np.unique(who[u,1]))
    save('pair_stats',z)
    print('matched comparison',len(i),r2(sr-ss),'peak coincidence',sync,np.mean(base),flush=True)
if __name__=='__main__':main()

