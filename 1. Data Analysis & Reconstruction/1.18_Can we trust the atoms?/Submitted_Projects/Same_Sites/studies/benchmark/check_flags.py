"""Descriptive audit of two completed runs. Only uses previously opened material."""
import sys,csv,math,itertools,json,hashlib
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median,mean
p=Path(__file__).resolve().parent
e=p/'evidence'
out=p/'checks'
out.mkdir(exist_ok=True)
def rows(q):
 with q.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def emit(name,data):
 with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f, fieldnames=list(data[0]))
  w.writeheader();w.writerows(data)
def get(q):return json.loads(q.read_bytes())
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
def mapping():
 return {x['path']:x['sha256'] for x in rows(e/'Inventory.csv')}
import numpy as np
from scipy.spatial.distance import cdist
sys.path.insert(0,str(e/'atoms/upstream'))
from atoms_challenge import metrics
def flags(xy,sm):
 # All three alarms are computed entirely from the two lists of predictions.
 dd=cdist(xy,sm)
 nn=dd.min(axis=1) if len(sm) else np.full(len(xy),np.inf)
 match=metrics.match_coordinates(xy,sm,2.)[0]
 unlinked=set(range(len(xy)))-set(match[:,0])
 return nn,dict(beyond4=set(np.flatnonzero(nn>4.)),beyond2=set(np.flatnonzero(nn>2.)),unlinked=unlinked)
def group(path):
 return {g:list(seq) for g,seq in itertools.groupby(rows(path),key=lambda q:q['image_id'])}
def validate_seeds():
 # Independent from scipy's smoothing and peak detection.
 q0=list(rows(out/'raw_sites.csv'))
 anchors=[];weights=np.exp(-np.arange(-4,5,dtype=float)**2/2);weights/=weights.sum()
 for f in sorted((e/'atoms-exp/images').glob('*.npz')):
  with np.load(f,allow_pickle=False) as t:raw=t['image'].astype(float)
  lo,hi=np.percentile(raw,[1,99]);z=(raw-lo)/max(1e-12,hi-lo)
  for axis in (0,1):
   z=np.apply_along_axis(lambda line:np.convolve(np.pad(line,4,mode='symmetric'),weights,mode='valid'),axis,z)
  for b in q0:
   if b['frame']!=f.stem:continue
   x,y=float(b['x']),float(b['y'])
   expected=[]
   for i in range(max(0,math.ceil(y-4)),min(z.shape[0],math.floor(y+4)+1)):
    for j in range(max(0,math.ceil(x-4)),min(z.shape[1],math.floor(x+4)+1)):
     val=z[i,j]
     ismax=val==z[max(i-4,0):i+5,max(j-4,0):j+5].max()
     expected.append((val,int(ismax and val>.25)))
   mx=max(t[0] for t in expected);n=sum(t[1] for t in expected)
   assert n==int(b['anchors_above_cut']) and abs(mx-float(b['peak_window_max']))<1e-12
   if b['status']=='lost':anchors.append([f.stem,b['site'],mx,n])
 assert len(anchors)==28 and sum(a[2]<=.25 for a in anchors)==27
 return len(q0)
def audit(domain):
 d=e/'atoms/results'/domain
 sites=group(d/'sites.csv');pairs=group(d/'pairs.csv')
 frames={r['image_id']:r for r in rows(d/'frames.csv')}
 records=[];xyz=[];discrepancies=[]
 for ident,seq in itertools.groupby(rows(d/'predictions.csv'),key=lambda q:q['image_id']):
  items=list(seq);pr=[[r for r in items if r['method']==m and r['x']] for m in ['raw','gaussian']]
  xy,sm=[np.array([(float(r['x']),float(r['y'])) for r in rr]).reshape(-1,2) for rr in pr]
  nn,methods=flags(xy,sm)
  order=sorted(range(len(xy)),key=lambda i:(float(pr[0][i]['confidence']),i))
  t=frames.pop(ident)
  assert len(xy)==int(t['raw_n']) and len(sm)==int(t['smooth_n'])
  assert len(xy)-len(methods['unlinked'])==int(t['links'])
  truth=sites[ident];ri={int(a['raw_index']):int(a['site']) for a in truth if int(a['raw_index'])>=0}
  si={int(a['site']) for a in truth if int(a['smooth_index'])>=0}
  missing=set(ri.values())-si
  lost=[{int(l['site_a']),int(l['site_b'])} for l in pairs.get(ident,[]) if l['raw_bias_px'] and not l['smooth_bias_px']]
  assert len(missing)==int(t['raw_only']) and len(lost)==int(t['raw_edges'])-int(t['shared_edges'])
  assert all(link&missing for link in lost)
  for label,flag in methods.items():
   hits={ri[j] for j in flag if j in ri}
   correct=hits&missing
   if label=='beyond4':assert hits==correct
   budget=len(flag);comp=set(order[:budget]);comp_hits=missing & {ri[j] for j in comp if j in ri}
   assert len(comp)==budget
   records.append(dict(image_id=ident,scene=t['group_id'],level=t['noise_level'],method=label,raw=len(xy),unflagged=len(xy)-budget,review=budget,
       fp_raw=budget-len(hits),retained=len(hits)-len(correct),marked=len(correct),lost_sites=len(missing),links_marked=sum(bool(link&correct) for link in lost),lost_links=len(lost),
       lowconf_marked=len(comp_hits),lowconf_links=sum(bool(link&comp_hits) for link in lost),random_expected=budget*len(missing)/max(len(xy),1)))
  if domain=='experimental':
   for j,z in enumerate(xy):
    xyz.append(dict(image_id=ident,raw_index=j,x=z[0],y=z[1],nearest=nn[j],flag=int(j in methods['beyond4']),unlinked=int(j in methods['unlinked']),state='unmatched' if j not in ri else ('lost' if ri[j] in missing else 'shared'),site=ri.get(j,-1)))
 assert not frames
 if xyz:emit('experimental_flags',xyz)
 emit(domain+'_check',records)
 by=[]
 for level in ['all']+sorted(set(t['level'] for t in records)):
  for k in ('beyond4','beyond2','unlinked'):
   vals=[r for r in records if r['method']==k and (level=='all' or r['level']==level)]
   ag={q:sum(t[q] for t in vals) for q in list(vals[0])[4:]}
   by.append(dict(domain=domain,level=level,tag=k,n_images=len(vals),n_groups=len(set(t['scene'] for t in vals)),**ag))
 print(domain,by[0],flush=True)
 return by
if __name__=='__main__':
 assert __debug__
 print('Independent intensity and peak reconstructions matched',validate_seeds(),flush=True)
 summary=audit('experimental')+audit('ladder')
 emit('flag_summary',summary)
