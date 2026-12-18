from measure import *
def read(k):
    with (root/k).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
info=json.loads((root/'check.json').read_text())
assert info['through']==12000
pop=read('population.csv');clans=read('lineages.csv');stats=read('comparison.csv')
assert len(pop)==12001 and len(clans)==10000 and len(stats)==242
for label,path in [('baseline',low),('stress',high)]:
    rows=[r for r in stats if r['group']==label]
    assert [int(r['t']) for r in rows]==list(range(0,12001,100))
    assert len(list(path.glob('s?????.npy')))==121
    assert sum(int(r[label]) for r in pop[:-1])==sum(int(r['time']) for r in rows)
    assert sum(int(r[label]) for r in clans)==int(pop[-1][label])
    assert np.all(np.diff([int(r['clans']) for r in rows])<=0)
    for i,r in enumerate(rows):
        assert int(r['pop'])==10000+int(r['births'])-int(r['deaths'])==int(pop[i*100][label])
        assert np.isfinite(np.load(path/f's{i*100:05}.npy')).all()
        if i:
            assert abs(float(r['rain'])-float(rows[i-1]['rain'])-sum(float(r[k]) for k in ['field','exit','move','entry']))<1e-6
    print('PASS',label,'121 finite snapshots, population and person-time balance, lineage census, 120 rain decompositions')
for im in high.glob('*.png'):
    from PIL import Image
    with Image.open(im) as p:
        assert p.size==(384,384)
        p.verify()
assert len(list(high.glob('*.png')))==52
assert len(read('behavior.csv'))==len(read('distance.csv'))==240
html=(root.parent/'Genesis-Pressure.html').read_text(encoding='utf8')
assert html.count('<section>')==7 and 'nan' not in __import__('re').sub('<[^>]+>', '', html).lower()
print('PASS high-pressure branch only, 12000 steps, 52 field images, seven report sections')

