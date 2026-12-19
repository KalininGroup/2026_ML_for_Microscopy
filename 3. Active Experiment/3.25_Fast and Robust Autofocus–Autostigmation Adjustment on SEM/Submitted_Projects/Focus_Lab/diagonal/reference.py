"""Independent, post-run tuple replay of a deterministic sample of every volume and cap."""
from pathlib import Path
from itertools import product
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from limit_guard import Bounds, run_search

GRID=list(product(range(4),repeat=3))
INDEX={x:i for i,x in enumerate(GRID)}
def shift(a,b,sgn=1):return tuple(x+sgn*y for x,y in zip(a,b))
def dist(a,b):return sum(abs(x-y) for x,y in zip(a,b))


def repeat(values,initial,cap,code):
    # This implementation does not import the new controller or its evaluator.
    used={}
    def request(q):
        point=shift(initial,q)
        used[point]=values[point]
        return used[point]
    box=Bounds(shift(GRID[0],initial,-1),shift(GRID[-1],initial,-1))
    result=run_search(request,float,box,steps=(2,1),cap=cap)
    path=[shift(initial,q) for q in result.path]
    end=path[-1]
    ref=[1,int(end==code),len(path),result.travel,int(result.reason=='guard'),0]
    options={}
    if result.reason=='fixed' and len(path)<=cap-2:
        for x in set(GRID)-set(used):
            changes=shift(x,end,-1)
            if max(map(abs,changes))>1 or sum(map(abs,changes))<2:continue
            axis=[end[:i]+(x[i],)+end[i+1:] for i,d in enumerate(changes) if d]
            options[x]=sum(used[end]-used[y] for y in axis)/len(axis)
    if not options:return [ref]*4,-1,path,path
    ranked=min(options,key=lambda x:(options[x],x))
    rd=[0]*6
    ru=[0]*6
    record=selected=None
    for x in set(GRID)-set(used):
        hist=used.copy()
        trail=path+[x]
        hist[x]=values[x]
        better=hist[x]>hist[end]
        best=x if better else end
        changed=better
        halted=False
        while changed and not halted:
            changed=False
            for i in range(3):
                center=best
                for d in (-1,1):
                    q=center[:i]+(center[i]+d,)+center[i+1:]
                    if q not in INDEX:continue
                    if q not in hist:
                        if cap-len(trail)<2:
                            halted=True
                            break
                        trail.append(q)
                        hist[q]=values[q]
                    if hist[q]>hist[best]:best,changed=q,True
                if halted:break
        if trail[-1]!=best:trail.append(best)
        assert len(trail)<=cap
        row=[1,int(best==code),len(trail),sum(dist(a,b) for a,b in zip(trail,trail[1:])),int(halted),int(better)]
        if x==ranked:record,selected=row,trail
        if x in options:rd=[a+b for a,b in zip(rd,row)]
        ru=[a+b for a,b in zip(ru,row)]
    return [ref,record,rd,ru],INDEX[ranked],path,selected


if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    folder=ROOT/'diagonal/results'
    total=branches=0
    with np.load(ROOT/'equal_tuning/scores.npz') as scores:
        for v in sorted(scores.files):
            grid=scores[v][3]
            h=len(grid)//2
            for cap in (25,15):
                with np.load(folder/str(cap)/(v+'.npz')) as file:
                    a=file['records']; p=file['paths']; q=file['pick']
                for k,code in enumerate(GRID):
                    i=(37*k+int(v[-2:])*7+cap)%64
                    values={s:float(grid[tuple(t+h for t in shift(s,code,-1))]) for s in GRID}
                    rows,pick,old,new=repeat(values,GRID[i],cap,code)
                    assert rows==a[k,i].tolist() and pick==q[k,i],(v,cap,k,i)
                    for j,seq in enumerate((old,new)):
                        assert [INDEX[x] for x in seq]==p[k,i,j,:len(seq)].tolist()
                    total+=1
                    if pick>=0:branches+=rows[-1][0]
    assert total==5120
    print('Independent diagonal replay matched',total,'placements and',branches,'possible first choices')

