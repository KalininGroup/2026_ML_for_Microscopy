"""Every original TIFF is decoded; every graph vertex is a real Step04 accepted centroid."""
import csv,io,json,hashlib,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
D=Path('actual_diagnostic');O=Path('batch21')
def read(n):return list(csv.DictReader((D/n).open()))
f=read('frames.csv');g=defaultdict(list)
for s in read('step04/refined_spots.csv'):
 if s['accepted']=='1':g[s['frame']].append(s)
sha=hashlib.file_digest(open('raw_input/raw.zip','rb'),'sha256').hexdigest();assert sha==json.loads((D/'step04/manifest.json').read_text())['raw_sha256']
out=[]
with zipfile.ZipFile('raw_input/raw.zip') as z:
 for i,r in enumerate(f,1):
  im=np.array(Image.open(io.BytesIO(z.read(r['frame']))));assert im.shape==(int(r['height']),int(r['width']))
  rr=g[r['frame']];xy=np.array([[float(s['x_refined_px']),float(s['y_refined_px'])] for s in rr]).reshape(-1,2);n=len(xy)
  assert np.all(xy>=0) and np.all(xy[:,0]<im.shape[1]) and np.all(xy[:,1]<im.shape[0])
  a,b=np.triu_indices(n,1);d=np.linalg.norm(xy[a]-xy[b],axis=1)
  # actual pixel-derived local maximum, an audit only, not a new peak or selection rule
  mx=[]
  for x,y in xy:
   ix=int(round(x));iy=int(round(y));p=im[max(0,iy-1):min(im.shape[0],iy+2),max(0,ix-1):min(im.shape[1],ix+2)]
   mx.append(float(p.max()))
  out.append(dict(frame=i,filename=r['frame'],tiff_width=im.shape[1],tiff_height=im.shape[0],detected=int(r['candidate_count']),accepted_vertices=n,measured_pairs=len(d),median_pair_px=float(np.median(d)) if len(d) else '',max_pair_px=float(np.max(d)) if len(d) else '',median_local_peak_count=float(np.median(mx)) if mx else '',raw_verified=1))
  if i%100==0:print('TIFF decoded',i,flush=True)
with (O/'all_frame_graphs.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('TOTAL',len(out),sum(s['accepted_vertices'] for s in out),sum(s['measured_pairs'] for s in out),flush=True)
