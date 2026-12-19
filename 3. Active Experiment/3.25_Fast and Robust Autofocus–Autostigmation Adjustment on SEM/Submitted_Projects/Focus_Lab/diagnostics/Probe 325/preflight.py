"""Exercise the locked scoring paths using made-up lattice motions only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths325 import *
from run_pairs import Swap,fast,call,exact
from summarize import rule,contrast,first
import itertools
def tests():
    def decision(x):return rule([dict(delta=i) for i in x])
    assert decision([-.11]*7)['decision']=='smaller'
    assert decision([.11]*7)['decision']=='larger'
    assert decision([.09]*7)['decision']=='inconclusive'
    assert not decision([.18]*5+[0,0])['trigger']
    assert not decision([2,.01,.01,.01,.01,.01,-1])['trigger']
    assert decision([.12]*6+[0.])['trigger']
    grid=list(itertools.product(range(-5,6),repeat=3))
    scores={p:-sum(x*x for x in p)for p in grid}
    jumps={p:(0,0,0)for p in grid}
    q=(2,0,0)
    ep=Swap(q,3,25,scores,jumps,replacement=(-2,0,0))
    a=call(ep,fast,'learn',(1,))
    assert ep.commands==[(-2,0,0),(0,0,0)]and exact(a) and a[3]<=25
    assert scores[(0,0,0)]==0 and jumps[q]==(0,0,0)
    ref=Swap(q,3,25,scores,jumps)
    b=call(ref,fast,'learn',(1,))
    assert ref.commands==[(0,0,0)]and b[3]<=25
    side=Swap((3,0,0),3,25,scores,jumps,replacement=(3,0,0))
    c=call(side,fast,'learn',(2,1))
    assert c[5]=='exit' and c[:3]==[6,0,0] and not exact(c)
    assert not exact([0,0,0,25,25,'truncated']) and exact([0,0,0,25,25,'guard'])
    assert len(set((v,*q)for v in views for q in start_list(v)))==3424
    for v in views:
        h=width(v)//2
        for z,x,y in start_list(v):
            assert abs(z)==h-1 and max(abs(x),abs(y))<h
    print('Synthetic motion, scorer, direction, leave-out and population checks passed.')
if __name__=='__main__':
    tests()
    import seal
    print('Upstream locked files and episode inputs',len(seal.existing()))

