from pathlib import Path
import json,sys,tempfile,os,gzip,shutil,numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
def structure(c,L,formula,model):
 if 'z' not in c:return None
 L=np.array(L);a,b=np.linalg.norm(L,axis=1);gamma=np.degrees(np.arccos(np.clip(L[0]@L[1]/a/b,-1,1)))
 z=np.array(c['z']);height=c['c']
 if model in ['B3','B4']:
  z=z*c['h0']/max(c['h'],1e-9);height=c['c15']
 return dict(formula=formula,cell=[a,b,height,90,90,gamma],elements=c['elements'],fractional_coordinates=np.c_[c['xy'],.5+z/height].tolist(),layer_group=c['layer'],wyckoff=c['wp'],prototype=c['gp'])
def generate_candidates(image,formula=None,config=None):
 # Single process per query. The legacy core opens relative files, so isolate temporary I/O.
 original=Path.cwd();sys.path.insert(0,str(ROOT))
 try:
  os.chdir(ROOT)
  from blind import solve
  from joint_candidate_generator import task
  from joint_candidate_ranking import ordering
  from template import js
  im=np.array(image,float);assert im.shape==(256,256)
  obs=(config or {}).get('observations')
  if obs is None:
   rows=sorted([r for r in solve(im)[0] if r['method']=='symmetry'],key=lambda r:r['loss'])
   obs=[{k:json.loads(r[k]) if k in ['L','uv','weights'] else float(r[k]) for k in 'L uv weights RMSE loss quality fold ac'.split()} for r in rows]
  if not formula:return dict(periods=obs,conditioned=False)
  import re,math
  parts=re.findall('([A-Z][a-z]?)([0-9]*)',formula);assert ''.join(a+b for a,b in parts)==formula
  v={a:int(b or 1) for a,b in parts};g=math.gcd(*v.values());q=''.join(k+str(v[k]//g) for k in sorted(v))
  with tempfile.TemporaryDirectory() as tmp:
   os.chdir(tmp)
   try:
    shutil.copytree(ROOT/'models','models');Path('inputs').mkdir();Path('pred').mkdir()
    Image.fromarray(im.astype('uint8')).save('inputs/query.png')
    Path('inputs/query.json').write_text(js(dict(q=q,rows=obs,seconds=0)))
    token='query'
    if (config or {}).get('oof'):
     token='cvquery'
     for ext in ['png','json']:Path('inputs/query.'+ext).rename('inputs/cvquery.'+ext)
    task(token);d=json.load(gzip.open('pred/'+token+'.gz'));order,F,s=ordering(d,json.load(open(ROOT/'weights.json'))['weights'])
    d['order']=order;d['features']=F.tolist()
    for model in ['B0','B3','B5','R5']:
     if order[model]:
      c=d['C'][order[model][0]];d[model]=structure(c,d['lat'][c['l']]['L'],q,model)
    return d
   finally:os.chdir(original)
 finally:os.chdir(original)
