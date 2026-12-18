from engine import World,T
from pathlib import Path
from types import MethodType
import math,extensions
w=World.load('../Language/observed/state.pt')
assert T.equal(w.gate_head,w.gate_gene) and not w.gate_trace.any()
s=Path('../Language/senses.py').read_text(encoding='utf-8-sig')
import textwrap
exec(textwrap.dedent(s[s.index('    def think('):]))
w.ecology();w.sense();h=w.hidden;r=w.rng.get_state()
think(w)
a=w.a.clone();old=w.hidden.clone();pred=w.pred.clone()
w.hidden=h;w.rng.set_state(r);w.think()
assert T.equal(old,w.hidden) and T.equal(pred,w.pred)
assert T.equal(a[:,:25],w.a[:,:25]) and T.equal(a[:,89:],w.a[:,89:])
assert not w.a[w.gate==0,25:89].any()
print('checkpoint',w.t,int(w.alive.sum()),'memory, critic and 50 non-acoustic outputs match. gate closed',int(((w.gate==0)&w.alive).sum()))
