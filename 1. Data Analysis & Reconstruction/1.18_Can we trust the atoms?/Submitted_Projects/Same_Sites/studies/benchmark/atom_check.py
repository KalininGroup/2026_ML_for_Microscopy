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
def atoms():
 import numpy as np
 from scipy.ndimage import maximum_filter
 from scipy.spatial.distance import cdist
 sys.path.insert(0,str(e/'atoms/upstream'))
 from atoms_challenge import baseline,metrics
 meta=mapping()
 base=e/'atoms/results/experimental'
 sit=list(rows(base/'sites.csv'))
 links=list(rows(base/'pairs.csv'))
 pred=list(rows(base/'predictions.csv'))
 byframe=[];missed=[];allpairs=[];extra=[];tab=[]
 for frame in sorted(set(r['image_id'] for r in sit)):
  path=e/'atoms-exp/images'/(frame+'.npz')
  assert sha(path)==meta[path.relative_to(e).as_posix()]
  with np.load(path,allow_pickle=False) as b:im=b['image'];ref=b['xy']
  h,w=im.shape
  near=lambda x,y:min(x,w-1-x,y,h-1-y)
  ix=[r for r in sit if r['image_id']==frame]
  assert np.allclose([[float(v['x']),float(v['y'])] for v in ix],ref,rtol=0,atol=1e-8)
  for tag,sigma in [('raw',0.),('gaussian',1.)]:
   result=baseline.predict(im,sigma,4,.25)
   pts=result['xy']
   archived=np.array([[float(r['x']),float(r['y'])] for r in pred if r['image_id']==frame and r['method']==tag])
   assert np.allclose(pts,archived,atol=1e-8,rtol=0)
   indices,dist=metrics.match_coordinates(pts,ref,2.)
   ids={j:i for i,j in indices}
   assert all(int(x[('raw' if tag=='raw' else 'smooth')+'_index'])==ids.get(j,-1) for j,x in enumerate(ix))
   if sigma==0:raw=ids;rawxy=pts;rawim=result['processed']
   else:sm=ids;smxy=pts;smim=result['processed']
  dist=cdist(ref,ref);np.fill_diagonal(dist,np.inf)
  m=(dist==dist.min(axis=1,keepdims=True))
  graph=set(map(tuple,np.argwhere(np.triu(m|m.T,1))))
  l0=[l for l in links if l['image_id']==frame]
  assert graph=={(int(l['site_a']),int(l['site_b'])) for l in l0}
  loc=[];ls=[];ex=[]
  for j,xy in enumerate(smxy):
   if j not in sm.values():
    ex.append(dict(frame=frame,index=j,x=xy[0],y=xy[1],edge_px=near(*xy),reference_distance=float(np.min(np.linalg.norm(ref-xy,axis=1)))))
  for l in l0:
   a,b=[int(l[z]) for z in ('site_a','site_b')]
   presA=a in raw and b in raw;presB=a in sm and b in sm
   assert presA==bool(l['raw_bias_px']) and presB==bool(l['smooth_bias_px'])
   status='shared' if presA and presB else 'lost' if presA else 'new' if presB else 'neither'
   ls.append(dict(frame=frame,a=a,b=b,status=status,closest_endpoint_px=min(near(*ref[a]),near(*ref[b])),reference_length=dist[a,b]))
  # A centroid can move at most two pixels per axis from its anchor.
  # A point matched within two pixels must start inside the +/-4 square.
  peaks=(maximum_filter(smim,size=9,mode='reflect')==smim)
  yy,xx=np.indices(im.shape)
  for j in sorted(raw):
   x,y=ref[j]
   window=(abs(yy-y)<=4)&(abs(xx-x)<=4)
   mx=float(smim[window].max())
   nmax=int((peaks & window & (smim>.25)).sum())
   cause='below_threshold' if mx<=.25 else 'no_peak_above_threshold' if not nmax else 'possible_anchor'
   rec=dict(frame=frame,site=j,x=x,y=y,edge_px=near(x,y),raw_x=rawxy[raw[j],0],raw_y=rawxy[raw[j],1],
     status='kept' if j in sm else 'lost',peak_window_max=mx,anchors_above_cut=nmax,
     raw_error=float(np.linalg.norm(rawxy[raw[j]]-ref[j])),nearest_smooth_px=float(np.linalg.norm(smxy-ref[j],axis=1).min()),
     lost_pairs=sum(j in (a['a'],a['b']) and a['status']=='lost' for a in ls),anchor_check=cause)
   if j in sm:assert nmax>0
   else:loc.append(rec)
   tab.append(rec)
  missed+=loc;extra+=ex;allpairs+=ls
  byframe.append(dict(frame=frame,raw_only=len(loc),extras=len(ex),closest_lost_site=min((b['edge_px'] for b in loc),default=''),
     lost=sum(t['status']=='lost' for t in ls),gained=sum(t['status']=='new' for t in ls),
     lost_both_beyond_2=sum(t['status']=='lost' and t['closest_endpoint_px']>2 for t in ls),no_valid_anchor=sum(t['anchors_above_cut']==0 for t in loc)))
 emit('frames',byframe);emit('raw_sites',tab);emit('unmatched',extra);emit('distances',allpairs)
 lost=[t for t in allpairs if t['status']=='lost']
 assert len(lost)==32 and len(missed)==28 and len(extra)==51
 ranks=list(rows(e/'atoms/results/ladder/frames.csv'))
 def selected(method,t):
  return {r['image_id'] for r in sorted(t,key=lambda r:(-float(r[method]),r['image_id']))[:math.ceil(.75*len(t))]}
 passed={r['image_id'] for r in ranks if float(r['f1'])>=.8}
 summary=[]
 for level in ['pooled']+sorted(set(r['noise_level'] for r in ranks)):
  t=[r for r in ranks if level=='pooled' or r['noise_level']==level]
  aa,bb,cc=[selected(k,t) for k in ('agreement','count_gap','starter')]
  summary.append(dict(stratum=level,n=len(t),keep=len(aa),agreement=len(aa&passed),gap=len(bb&passed),starter=len(cc&passed),
    kept_by_both=len(aa&bb),agreement_only=len(aa-bb),agreement_only_pass=len((aa-bb)&passed),gap_only_pass=len((bb-aa)&passed)))
 emit('rankings',summary)
 assert [summary[0][q] for q in ('agreement','gap','starter')]==[3597,3599,3521]
 a=dict(extra_max_edge=max(x['edge_px'] for x in extra),extra_min_distance=min(x['reference_distance'] for x in extra),
  lost_column_min_edge=min(x['edge_px'] for x in missed),lost_column_med_edge=median(x['edge_px'] for x in missed),
  anchor_reason=dict(Counter(x['anchor_check'] for x in missed)),lost_without_anchor=sum(x['anchors_above_cut']==0 for x in missed),
  frames_lost=sum(y['lost']>0 for y in byframe),lost_links_missing_anchor=sum(any(z['frame']==l['frame'] and z['site'] in (l['a'],l['b']) and z['anchors_above_cut']==0 for z in missed) for l in lost),
  by_margin={str(q):[sum(x['edge_px']>q for x in missed),sum(l['closest_endpoint_px']>q for l in lost)] for q in [2,4,8,12,16]},
  pooled=summary[0],within={k:sum(r[k] for r in summary[1:]) for k in ('agreement','gap','starter','keep')})
 return a

if __name__=='__main__':
 a=atoms()
 (out/'atom_summary.json').write_text(json.dumps(a,indent=2,default=lambda v:v.item()),encoding='utf8')
 print((out/'atom_summary.json').read_text(encoding='utf8'))
