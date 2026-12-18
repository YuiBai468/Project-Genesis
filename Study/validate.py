"""Independent file counts, ancestry and aggregate checks for the study."""
from summary import *
assert last==12000 and len(history)==121
for r in history:
    assert r['n']==10000+r['births']-r['deaths'] and (r['n']==12000 or r['t']==0)
assert c.shape==(121,10001) and np.array_equal(c.sum(1),[r['n'] for r in history])
assert last==int(read('metrics')[-1]['t'])
assert len(death)==int(h['deaths'])
assert matrix.sum()==12000 and numbers.sum()==10000 and (matrix.sum(1)==bygroup('eat31')).all()
assert len(list(d.glob('*.png')))==39
for phase,k in [(2400,1),(12000,3)]:
    trials=read(f'garden{phase}')
    assert len(trials)==12*k
    for r in trials:
        z=np.load(d/f"trial{phase}_{r['seed']}_{r['condition']}.npz")
        ids=z['ids'][z['order'].argsort()]
        assert np.array_equal(rootids[ids[1024:]],ids[512:1024])
        raw=z['raw'][z['group']==['random','ancestor','current'].index(r['group'])]
        assert len(raw)==512 and int(raw[:,0].sum())==r['survivors']
        assert np.isclose(raw[:,1].mean(),r['alive_steps'])
        assert np.isclose(raw[:,2].sum()/raw[:,1].sum(),r['harvest'])
for phase in (6000,12000):
    contests=read(f'contest{phase}')
    assert len(contests)==9
    for r in contests:
        assert r['initial']+r['total']-r['deaths']==r['remaining']
assert '待测' not in (root.parent/'Genesis-Study.html').read_text(encoding='utf8')
print('PASS | 121 censuses, 39 images, event balances, genealogy, 16 survival trials, 6 reproductive contests, final HTML')


