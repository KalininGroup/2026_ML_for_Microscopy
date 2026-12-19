"""Only materialize frame descriptors here. No episode or ranking evaluation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from concurrent.futures import ProcessPoolExecutor
from sem_fastgym.oob_synth import GridImages,GridSynth,load_bundled_fit
from baselines.tables import scalar_measures,fft_polar_features,_POLAR_TOTAL_CFG
from optics import image_features
def build(v):
 out=work/'cache'/(v+'.npz')
 if out.exists():return v,'exists'
 gi=GridImages(data,v,cache_size=1500)
 fit=load_bundled_fit(v,expected_n_images=len(gi.offsets())-1)
 assert fit is not None
 syn=GridSynth(gi,fit)
 with np.load(ctrl/'features'/(v+'.npz'))as f:
  check={tuple(c):(k.tobytes().hex(),x)for c,k,x in zip(f['xyz'],f['keys'],f['x'])}
 h=max(x[0] for x in check);m=h+2
 size=(2*m+1,)*3
 X=np.empty((*size,16)); B=np.empty(size)
 measures={}
 keys=np.empty(size,dtype='S64')
 for i in np.ndindex(*size):
  p=tuple(j-m for j in i)
  im,info=syn.frame(p)
  assert im.shape==(388,388)and im.dtype==np.uint8
  digest=hashlib.sha256(im.tobytes()).hexdigest()
  keys[i]=digest
  x=image_features(im)
  if p in check:
   k,prev=check[p]
   assert bytes.fromhex(k).decode()==digest and np.array_equal(prev,x)
  X[i]=x
  smooth=cv2.GaussianBlur(im.astype(np.float32),(5,5),0,borderType=cv2.BORDER_DEFAULT)
  z=image_features(smooth)[:2]
  B[i]=np.logaddexp(*z)
  q=scalar_measures(im)
  q['variance_med3']=float(cv2.medianBlur(im,3).astype(np.float64).var())
  q['polar_total']=float(fft_polar_features(im,polar=_POLAR_TOTAL_CFG)[0])
  if not measures:measures={'measure__'+k:np.empty(size)for k in q}
  for k,y in q.items():measures['measure__'+k][i]=y
 assert all(np.isfinite(q).all() for q in [X,B,*measures.values()])
 out.parent.mkdir(parents=True,exist_ok=True)
 with out.with_suffix('.tmp').open('wb')as f:np.savez(f,x=X,blur=B,hashes=keys,h=h,**measures)
 out.with_suffix('.tmp').replace(out)
 return v,size,len(check),sha(out)
if __name__=='__main__':
 print(now(),flush=True)
 with ProcessPoolExecutor(int(os.environ.get('WORKERS','10')))as ex:
  for item in ex.map(build,vols):print(now(),*item,flush=True)

