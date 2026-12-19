"""Step20 research run: same six alternative raw-pixel localization models as pilot."""
import csv,io,zipfile,json,os,time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
# Shared, previously executed fit definitions; no code from data inputs.
exec(open('raw_analysis/study_raw.py').read().split('def mad(a):')[1].split('def write(name,rr):')[0].join(['def mad(a):','']))
ROOT=Path('actual_diagnostic'); OUT=Path('batch20')
def read(p):return list(csv.DictReader((ROOT/p).open()))
frames=read('frames.csv');metric=read('step19/frame_metric_evidence.csv');selected={int(s['frame']) for s in metric if s['reason']!='outside candidate set'}
groups=defaultdict(list)
for s in read('step04/refined_spots.csv'):
 if s['accepted']=='1':groups[s['frame']].append(s)
MODELS=['ellipse_r4','ellipse_r5','ellipse_r7','moffat_r5','moffat_r7','ellipse_sqrtw']
def worker(i):
 f=frames[i-1]['frame']
 with zipfile.ZipFile('raw_input/raw.zip') as z:im=np.array(Image.open(io.BytesIO(z.read(f))))
 output=[]
 for s in groups[f]:
  base=np.array([float(s['x_refined_px']),float(s['y_refined_px'])]); fits=[]; rows=[]
  for model in MODELS:
   try:
    x0,y0=map(float,(s['x_initial_px'],s['y_initial_px']))
    if not (7<=round(x0)<im.shape[1]-7 and 7<=round(y0)<im.shape[0]-7):raise ValueError('edge')
    xy,ok,rms=fit(im,s,model)
   except (ValueError,IndexError,RuntimeError,FloatingPointError,np.linalg.LinAlgError):
    xy=np.array([np.nan,np.nan]);ok=False;rms=np.nan
   if ok:fits.append(xy)
   rows.append(dict(frame=i,spot_id=s['spot_id'],method=model,x=xy[0],y=xy[1],success=int(ok),fit_rms_counts=rms))
  coords=np.array([base,*fits]);consensus=np.median(fits,axis=0) if len(fits)>=4 else base
  spread=float(np.max(np.linalg.norm(coords[:,None]-coords[None,:],axis=-1)))
  output.append(dict(frame=i,filename=f,spot_id=s['spot_id'],x_original=base[0],y_original=base[1],x_consensus=consensus[0],y_consensus=consensus[1],successful_models=len(fits),max_spread_px=spread,shift_px=float(np.linalg.norm(consensus-base)),snr=float(s['snr']),model_rows=rows))
 return i,output

def main():
 cache=OUT/'checkpoints';cache.mkdir(exist_ok=True)
 done={int(p.stem) for p in cache.glob('*.json')};n=len(done);t=time.time()
 with ProcessPoolExecutor(max_workers=min(8,os.cpu_count() or 1)) as ex:
  futures={ex.submit(worker,i):i for i in sorted(selected-done)}
  for fut in as_completed(futures):
   i,r=fut.result();p=cache/f'{i}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(p);n+=1
   if n%5==0 or n==len(selected):print(f'{n}/{len(selected)} frames | {time.time()-t:.1f} s',flush=True)
 out=[];modelrows=[]
 for i in sorted(selected):
  for r in json.loads((cache/f'{i}.json').read_text()):
   modelrows.extend(r.pop('model_rows'));out.append(r)
 for name,rr in [('consensus_centers.csv',out),('model_centers.csv',modelrows)]:
  with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 print('complete',len(out),len(modelrows),flush=True)
if __name__=='__main__':main()
