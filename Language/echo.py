"""Does the real next call echo the sender's peak more than a same-volume substitute?"""
from analysis_common import *
rows=[]
for f in sorted((obs/'streams').glob('pair*.npz')):
    with np.load(f) as z:
        t=z['t'];who=z['who'];v=z['voice'];act=z['act'];donor=z['donor'].astype('f4')
        # Rebuild intensity-preserving intervention on the unclipped inputs.
        g=z['ctx'][:,8:10,None]
        heard=z['ear'].astype('f4')
        perm=np.take_along_axis(v,z['permutation'].astype(int),axis=1)
        peak=v.argmax(1)
        calls=act[:,:,25:89].clip(0)
        aa=calls.argmax(2)
        sat=np.zeros((len(t),3),bool)
        for i,r in enumerate([v*0,perm,donor]):
            xx=heard+g*(r-v)[:,None]
            sat[:,i]=np.max(abs(xx),axis=(1,2))>=2
        selfa=(who[:,0]==who[:,6])
        # Detect donor voicing that could not be produced by one actuator, and clipped counterfactuals.
        valid=~(sat.any(1)|selfa|(donor.max(1)>1)|(donor.sum(1)==0))
        for step in np.unique(t):
            m=t==step
            row=dict(t=step,n=m.sum(),others=(who[m,1]!=who[m,6]).sum(),saturated=sat[m].any(1).sum(),selfdonor=selfa[m].sum(),over=(donor[m].max(1)>1).sum())
            for suffix,subset in [('',m),('Clean',m&valid)]:
                row['n'+suffix]=subset.sum()
                c=calls[subset];a=aa[subset]
                p=peak[subset]
                for j,name in enumerate(['real','drop','shuffled','other']):
                    row[name+suffix]=(a[:,j]==p).sum()
                for j,nm in [(0,'actual'),(3,'substituted')]:
                    row[nm+'Amp'+suffix]=float(c[np.arange(len(p)),j,p].sum())
                row['shift'+suffix]=float(np.abs(c[:,0]-c[:,3]).mean(1).sum())
            rows.append(row)
write('echo_steps',rows)
def stat(rows,tag=''):
    denom=sum(r['n'+tag] for r in rows)
    return {k:sum(r[k+tag] for r in rows)/denom for k in ['real','drop','shuffled','other','actualAmp','substitutedAmp','shift']}|{'n':int(denom)}
agg=dict(all=stat(rows),strict=stat(rows,'Clean'),
    blocks=[stat([r for r in rows if t<=r['t']<t+800]) for t in range(12000,rows[-1]['t']+1,800)])
save('echo',agg)
print('echo',agg['all'],agg['strict'])

