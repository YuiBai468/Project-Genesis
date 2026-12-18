from analysis_common import *
from zipfile import ZipFile
from base64 import b64decode
m=stats('overview');p=stats('pair_stats')
assert m['start']==12000 and m['end']==24000 and m['initial']==5282
assert m['initial']+m['births']-m['deaths']==m['n']
assert len(list((obs/'streams').glob('frame*.npz')))==240
assert len(list(files('m')))==len(list(files('p')))==240
assert len(table_data('timeline'))==120
assert sum(int(r['observations']) for r in table_data('timeline'))==m['observations']
assert sum(int(r['n']) for r in table_data('echo_steps'))==p['n']==stats('echo')['all']['n']
assert len(table_data('echo_steps'))==374
assert len(np.load(results/'final_ids.npy'))==m['n']
assert sum(int(k['frames']) for k in table_data('families'))==stats('cohort')['frames']
assert len(stats('clips'))==stats('cohort')['examples']
for c in stats('clips'):
    assert len(b64decode(c['spectrum']))==96*64
    assert len(c['hearing'])==len(c['ctx'])==96
assert (obs/'state.pt').stat().st_size>5e9
with ZipFile(obs/'state.pt') as z:assert any(x.endswith('data.pkl') for x in z.namelist())
for k in ['intervention','decoding','motifs','lag','blocks']:
    assert all('nan' not in str(r).lower() for r in table_data(k))
assert (root.parent/'Genesis-Language.html').read_text(encoding='utf8').count('<section>')==6
print('PASS: checkpoint archive, birth/death balance, 240 chunks, 120 time bins, 374 direct-source samples, clips, finite tables, 6 sections')
print('Raw stream bytes',sum(f.stat().st_size for f in (obs/'streams').glob('*.npz')))
print('Derived bytes',sum(f.stat().st_size for f in der.glob('*.npz')))

