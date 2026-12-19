"""Post hoc upper bound for the fixed 50-acquisition coordinate-search schedule.
Give the search an oracle choice of any legally visited point, ignoring the gradient entirely.
It may never realize all these choices with one sharpness function. Failure under this
relaxation certifies impossibility within the schedule. A possible outcome proves nothing."""
import itertools,functools,json,csv
from pathlib import Path
p=Path(__file__).parent
records=json.loads((p/'Pilot.json').read_text())
assert records['cap']==50
@functools.lru_cache(None)
def possible(xyz,axis,left,changed,mode):
 if not any(xyz):return True
 if left<5:return False
 # Even if one step per axis is enough, a free oracle can displace <=1 site per scheduled visit.
 x=xyz[axis]
 if mode=='open' and abs(x)>=6:return False # a probe exits the margin, so cannot report STOP
 base=4-int(mode=='clamp' and abs(x)==4)
 for mv in (-1,0,1):
  if mode=='clamp' and abs(x+mv)>4:continue
  if mv==0 and axis==2 and not changed:continue # no improvement in a full round ends the search
  pos=xyz[:axis]+(x+mv,)+xyz[axis+1:]
  used=base+abs(mv)
  if possible(pos,(axis+1)%3,left-used,(changed or bool(mv)) if axis!=2 else False,mode):return True
 return False
def process(mode):
 seen={}
 for v in records['volumes']:
  for r in csv.DictReader((p/'pilot-run'/v/(mode+'-gradient.csv')).read_text().splitlines()):
   st=tuple(int(r['start_i'+ax]) for ax in 'zxy')
   can=possible(st,0,49,False,mode)
   assert not int(r['success']) or can
   seen[st]=can
 return {'starts':len(seen),'impossible':[s for s in seen if not seen[s]],'n_infeasible':sum(not x for x in seen.values()),'face_infeasible':sum(not x and max(map(abs,s))==4 for s,x in seen.items())}
out={c:process(c) for c in ['open','clamp']}
print([(c,x['n_infeasible'],x['face_infeasible']) for c,x in out.items()])
(p/'schedule-bound.json').write_text(json.dumps(out,indent=2),encoding='utf8')