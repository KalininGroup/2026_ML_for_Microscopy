"""Export two aligned intensity planes and separate warning / audit records."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import csv,base64,json
p=Path(__file__).resolve().parent
def table(path):
 with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def frame_rows(path,key,val):return [r for r in table(path) if r[key]==val]
def scale(v):return base64.b64encode(np.clip(np.rint(v*255.),0,255).astype('uint8').tobytes()).decode()
def build():
 records=[]
 scores={r['image_id']:r for r in table(p/'evidence/atoms/results/experimental/frames.csv')}
 checks=p/'checks'
 for f in sorted((p/'evidence/atoms-exp/images').glob('*.npz')):
  with np.load(f,allow_pickle=False) as dat:raw=dat['image'].astype(float); xy=dat['xy']
  assert raw.shape==(128,128)
  lo,hi=np.percentile(raw,[1,99]);z=(raw-lo)/(hi-lo)
  g=gaussian_filter(z,1.)
  rr=frame_rows(checks/'experimental_flags.csv','image_id',f.stem)
  flagged=[[round(float(r['x']),5),round(float(r['y']),5),round(float(r['nearest']),4)] for r in rr if r['flag']=='1']
  answers=[r['state'] for r in rr if r['flag']=='1']
  links=[];gains=[]
  for t in frame_rows(checks/'distances.csv','frame',f.stem):
   if t['status'] in ['lost','new']:
    (links if t['status']=='lost' else gains).append(xy[[int(t['a']),int(t['b'])]].round(5).tolist())
  extra=[[float(r['x']),float(r['y'])] for r in frame_rows(checks/'unmatched.csv','frame',f.stem)]
  coords=[[float(r['x']),float(r['y'])] for r in frame_rows(checks/'raw_sites.csv','frame',f.stem) if r['status']=='lost']
  records.append(dict(image_id=f.stem,raw=scale(z),smooth=scale(g),peaks=flagged,n=len(rr),
        check=dict(filtered_f1=float(scores[f.stem]['f1']),raw_pairs=int(scores[f.stem]['raw_edges']),answers=answers,links=links,gains=gains,extra=extra,sites=coords)))
 assert sum(len(t['peaks']) for t in records)==32 and sum(len(t['check']['sites']) for t in records)==28
 assert sum(len(t['check']['links']) for t in records)==32 and sum(len(t['check']['gains']) for t in records)==5
 assert sum(len(t['check']['extra']) for t in records)==51
 noise=[{k:int(t[k]) for k in ['review','marked','lost_sites','fp_raw']} for t in table(checks/'flag_summary.csv') if t['level'].startswith('noise-') and t['tag']=='beyond4']
 assert len(noise)==12
 b=(p/'display.template').read_text(encoding='utf-8')
 (p/'Inspect.html').write_bytes(b.replace('@@PACK@@',json.dumps([records,noise],separators=(',',':'))).encode())
if __name__=='__main__':build()
