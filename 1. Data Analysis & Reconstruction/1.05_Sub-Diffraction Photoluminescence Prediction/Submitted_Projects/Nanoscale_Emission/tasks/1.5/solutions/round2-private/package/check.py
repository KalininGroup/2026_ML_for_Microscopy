"""Rescore persisted predictions independently. No fit or model imports."""
from pathlib import Path
import math,json,hashlib,sys,statistics
import numpy as np
D=Path.cwd()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(rows):
    if not rows:return None
    n=len(rows)
    return dict(n=n,rmse=math.sqrt(sum(e*e for e,w,s in rows)/n),bias=sum(e for e,w,s in rows)/n,
                coverage=sum(abs(e)<=w for e,w,s in rows)/n,width=sum(2*w for e,w,s in rows)/n,
                interval_score=sum(2*w+20*max(0,abs(e)-w) for e,w,s in rows)/n)
def audit(obj,y):
    panel=obj['panel']
    cases=set(range(880))
    corners={i for i in cases if (i//40<6 or i//40>=16) and (i%40<10 or i%40>=30)}
    expected={'dev':cases-corners,'confirm':corners,'review':cases}[panel]
    available=cases-corners if panel=='dev' else cases
    def box(i):
        r,c=divmod(i,40)
        return (r//11,c//8) if panel=='review' else ((r>=6)+(r>=16),c//10)
    def gap(pool,held):
        rs,cs=zip(*(divmod(i,40) for i in held))
        a,b,l,h=min(rs)-3,max(rs)+3,min(cs)-3,max(cs)+3
        return {i for i in pool if not (a<=i//40<=b and l<=i%40<=h)}
    seen=set();rows=[]; blocks=[]
    for b in obj['blocks']:
        ix=b['ix']
        assert len(set(ix))==len(ix) and not seen.intersection(ix)
        assert set(ix)=={i for i in expected if box(i)==box(ix[0])}
        seen.update(ix)
        tr=gap(available,ix)
        assert b['train']==len(tr)
        cal=[]
        for a,z in [(0,6),(6,16),(16,22)]:
            for c in range(0,40,10):
                inside={i for i in tr if a<=i//40<z and c<=i%40<c+10}
                if inside:
                    assert 0<len(gap(tr,inside))
                    cal.append(len(inside))
        assert cal==[t[1] for t in b['cal']] and sum(cal)==len(tr)
        dy,dx=b['shift']
        assert -14<=dy<=6 and -14<=dx<=14
        fold=[]
        for i,p in zip(ix,b['pred'],strict=True):
            r,c=divmod(i,40)
            inside=0<=(r+.5)*64/22-.5+dy<=63 and 0<=(c+.5)*128/40-.5+dx<=127
            e=p-float(y[r,c])
            assert math.isfinite(e) and math.isfinite(b['hw']) and b['hw']>0
            fold.append((e,b['hw'],inside))
        rows.extend(fold)
        blocks.append(dict(**stats(fold),origin=divmod(ix[0],40),shift=b['shift'],outside=sum(not r[2] for r in fold)))
    assert seen==expected
    return dict(**stats(rows),blocks=blocks,clamped=stats([r for r in rows if not r[2]]),inside=stats([r for r in rows if r[2]]))
def collect():
    results={}
    for v in map(json.loads,(D/'ledger.jsonl').read_text().splitlines()):
        if v['event']!='end' or v['status']!='ok' or v['panel']=='map':continue
        f=D/('pred-%s.json'%v['n'])
        assert sha(f)==v['pred_sha']
        panel,m=v['panel'],v['method']
        obj=json.loads(f.read_text())
        assert obj['panel']==panel and obj['method']==m
        q=audit(obj,np.load(D/'problems'/panel/'data/pl.npy'))
        assert v['hillclimb']==float(format(q['rmse'],'.6g'))
        arms=results.setdefault(panel,{})
        if m in arms:assert arms[m]==q
        arms[m]=q
    return results
if __name__=='__main__':
    results=collect()
    for panel,arms in results.items():
        for m,q in arms.items():
            print(panel,m,*[round(q[k],3) for k in ('rmse','coverage','width','interval_score')],[(round(b['rmse'],1),round(b['bias'],1)) for b in q['blocks']])
