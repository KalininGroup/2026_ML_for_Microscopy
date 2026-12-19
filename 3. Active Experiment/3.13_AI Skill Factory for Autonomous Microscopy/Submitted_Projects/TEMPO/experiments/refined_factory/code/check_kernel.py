import sys,signal,math,json
from pathlib import Path
from planner_check import validate,FUNCS
def check(t,src):
    code=validate(src.strip().removeprefix("```python").removesuffix("```").strip())
    ns={'__builtins__':FUNCS}
    exec(code,ns)
    cases=0
    def test(x,y,want):
        nonlocal cases
        got=ns['choose'](x,y)
        if isinstance(want,bool):ok=got is want
        elif isinstance(want,tuple):ok=type(got)==tuple and len(got)==2 and all(math.isclose(a,b,abs_tol=1e-6) for a,b in zip(got,want))
        else:ok=math.isclose(got,want,abs_tol=1e-6)
        if not ok:raise ValueError(f'xs={x} ys={y} wanted {want} got {got}')
        cases+=1
    if t=='center_c2_aperture':
        for a in range(-12,13):
            for n in (1,2,3,10,11):
                k=max(-9,min(9,a))
                test([1600-a*348]*n,[-1200-a*348]*n,(k,-k))
        test([1600]*8+[100000],[-1200]*8+[-80000],(0,0))
    if t=='eucentric_height':
        for col in range(-120,121):
            val=col*1000
            test([0,col,12],[.01,10],val if abs(val)<=115000 else 200000)
        for x,y,w in [([3,-4,20],[.01,2],-1000),([1,2,10],[.01,2],200000),([0,1,20],[.01,2],0),([1,0,15],[0,2],200000)]:
            test(x,y,w)
    if t=='find_particles':
        for ar in (1,1.5,2.3,2.4,4,12):
            for d in range(1,155):
                for lo,hi in [(1,1.6),(3,50)]:
                    test([d,ar],[20,60,lo,hi],(lo==3)==(ar>2.3) and 20<=d*(.80 if ar>2.3 else .86)<=60)
    if t=='raster_count':
        for r in range(0,81,5):
            for c in range(0,81,5):
                for dr,dc in [(4,5),(3,6),(6,15),(10,10),(20,20)]:
                    for cos,sin in [(1,0),(0,1),(.6,.8)]:
                        x,y=c+dc/2-50,r+dr/2-50
                        test([r,r+dr,c,c+dc],[100,1,40,60,cos,sin],min(r,c)>0 and max(r+dr,c+dc)<100 and dr>=4 and dc<2.4*dr and abs(cos*x+sin*y)<20 and abs(sin*x-cos*y)<30)
    assert cases
    return code,cases
if __name__=='__main__':
    signal.alarm(5)
    d=Path(sys.argv[1])
    code,n=check(d.parent.name,(d/'proposal.txt').read_text())
    (d/'checks.json').write_text(json.dumps({'passed':n}))
    (d/'kernel.txt').write_text(code)
