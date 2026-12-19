"""Post-run diagnostic. No policy or controller import. Use observed support equivalence classes.
Independently recover the possible goals and rank them from the original PNG pixels.
"""
import numpy as np,cv2,os,csv,re,hashlib,json,sys
from collections import defaultdict,Counter
from pathlib import Path
from itertools import product
from functools import lru_cache
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
result=root/'results'
raw=Path(os.environ['SEM_DATA'])
meta=json.loads((root/'lock.json').read_bytes())
repo=Path(os.environ['TRAVEL_ROOT'])
def rank(img):
    a=img.astype(np.float32)
    value=[]
    for j in range(4):
        dx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3)
        dy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3)
        ex=np.mean(dx**2,dtype=np.float64)
        ey=np.mean(dy**2,dtype=np.float64)
        value.append(np.log(max(ex,1e-6)+max(ey,1e-6)))
        if j<3:a=cv2.pyrDown(a)
    return float(np.mean(value))
rows=[]
for v,h in sorted(meta['half'].items()):
    images={tuple(map(int,re.findall(r'[+-]?\d+',p.name))):p for p in (raw/v).glob('img_Z*_X*_Y*.png')}
    scales=[sorted({q[j]for q in images})for j in range(3)]
    assert len(images)==(2*h+1)**3 and all(t[h]==0 for t in scales)
    with np.load(repo/'control-study/features'/(v+'.npz'),allow_pickle=False)as data:
        keys={tuple(u):k.decode()for u,k in zip(data['xyz'],data['keys'])}
        full_scores={tuple(u):float(np.logaddexp(x[::4],x[1::4]).mean())for u,x in zip(data['xyz'],data['x'])}
    @lru_cache(None)
    def score(p):
        key=tuple(s[i+h]for s,i in zip(scales,p))
        im=cv2.imread(str(images[key]),cv2.IMREAD_GRAYSCALE)
        assert im.shape==(388,388) and hashlib.sha256(im.tobytes()).hexdigest()==keys[p]
        val=rank(im)
        assert abs(val-full_scores[p])<1e-9
        return val
    for kind in ('wall','translated'):
        with np.load(result/(v+'-'+kind+'.npz'),allow_pickle=False)as a:
            loc=a['locations'].astype(int)
            expected=a['results'][1,a['arms'].tolist().index('shortlist')]
            blind=a['results'][1,a['arms'].tolist().index('blind')]
        # For identical visible limits, the image-blind decision cannot distinguish these possible goals.
        observations=defaultdict(list)
        for i,(z,x,y,*start) in enumerate(loc.tolist()):
            c=(z,x,y)
            if kind=='wall':
                lo=[-1 if j==1 else -h for j in c];hi=[1 if j==-1 else h for j in c]
            else:lo=[j-h+1 for j in c];hi=[j+h-1 for j in c]
            visible=tuple((a-r,b-r)for a,b,r in zip(lo,hi,start))
            observations[visible].append((i,tuple(start)))
        blindhits=0;ok=0;support=Counter();alternatives=set()
        for bounds,cases in observations.items():
            targets={tuple(-u for u in q) for _,q in cases}
            assert len(cases)==len(targets)
            support[len(targets)]+=len(cases)
            assert len({tuple((blind[i,:3]-q).tolist()) for i,q in cases})==1
            assert sum(int(np.all(blind[i,:3]==0)) for i,_ in cases)==1
            blindhits+=1
            for i,start in cases:
                scores={}
                for goal in targets:
                    assert all(lo<=u<=hi for u,(lo,hi)in zip(goal,bounds))
                    offset=tuple(a+b for a,b in zip(start,goal))
                    scores[goal]=score(offset)
                    if any(offset):alternatives.add(offset)
                best=max(scores,key=scores.get)
                assert list(expected[i,:3])==[a+b for a,b in zip(best,start)]
                assert expected[i,3]<=len(targets)+2 and expected[i,-1]==4
                ok+=int(all(a+b==0 for a,b in zip(best,start)))
        zero=(0,0,0)
        gap=score(zero)-max(map(score,alternatives))
        rows.append(dict(v=v,kind=kind,n=len(loc),blind_hits=blindhits,shortlist_hits=ok,max_charges=int(expected[:,3].max()),
          rival_offsets=len(alternatives),smallest_score_gap=gap,better_anywhere_on_grid=sum(t>full_scores[zero]for t in full_scores.values()),
          one=support[1],two=support[2],four=support[4],eight=support[8]))
for kind in ('wall','translated'):
    rr=[r for r in rows if r['kind']==kind]
    print(kind,{k:sum(r[k]for r in rr)for k in ('n','blind_hits','shortlist_hits','one','two','four','eight')},
          'max charges',max(x['max_charges'] for x in rr),'minimum gap',min(x['smallest_score_gap']for x in rr),
          'volumes with better full-grid rival',sum(r['better_anywhere_on_grid']>0 for r in rr))
with (result/'candidate_audit.csv').open('w',newline='',encoding='utf8')as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
