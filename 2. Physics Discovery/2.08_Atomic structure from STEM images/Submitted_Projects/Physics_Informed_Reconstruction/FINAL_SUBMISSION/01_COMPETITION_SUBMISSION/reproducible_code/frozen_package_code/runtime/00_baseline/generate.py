from blind import solve
from joint_candidate_generator import task,fold
from template import js
from PIL import Image
from pathlib import Path
import numpy as np,json,csv,time,traceback,multiprocessing as mp,shutil,hashlib,sys
H=next(Path('../..').glob('Hack*CS*1/02*'))
old=set(json.load(open('cv.json')).values())
rows=[r for r in csv.DictReader(open(H/'data_manifest.csv')) if r['split']=='train' and r['sample_id'] not in old and fold(r['formula'])==0]
rows.sort(key=lambda r:hashlib.sha256(('v1/'+r['sample_id']).encode()).digest())
def go(r):
 t=time.time();token='cv'+r['sample_id'];p=Path('inputs',token+'.json')
 try:
  if not p.exists():
   src=H/r['file'];assert hashlib.sha256(src.read_bytes()).hexdigest()==r['sha256']
   shutil.copyfile(src,p.with_suffix('.png'));im=np.array(Image.open(src),float)
   rr=sorted([r for r in solve(im)[0] if r['method']=='symmetry'],key=lambda r:r['loss'])
   obs=[{k:json.loads(r[k]) if k in ['L','uv','weights'] else float(r[k]) for k in 'L uv weights RMSE loss quality fold ac'.split()} for r in rr]
   p.write_text(js(dict(q=r['formula'],rows=obs,seconds=time.time()-t)))
  return token,task(token),time.time()-t
 except Exception:return token,traceback.format_exc()
if __name__=='__main__':
 rows=rows[:int(sys.argv[1])];print(len(rows));Path('selection.json').write_text(js(rows))
 with mp.get_context('fork').Pool(7) as pool:
  for j,x in enumerate(pool.imap_unordered(go,rows)):print(j,x,flush=True)
