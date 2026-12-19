"""Make a single offline figure explorer using locked prediction indices and native inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
from PIL import Image
import base64
from scipy.ndimage import gaussian_filter
def png(a):
 f=io.BytesIO()
 Image.fromarray(a).save(f,format='PNG')
 return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode('ascii')
def build():
 catalog={}
 for ds in ('experimental','wei','blur'):
  folder=out/ds
  rr=records(ds);values=get(folder/'measurements.json')
  with np.load(folder/'assignments.npz',allow_pickle=False) as dat:p=dat['pairs'];offsets=dat['offsets']
  for i,r in enumerate(rr):
   x=case(r);y=case(r,'xy');e=edges(y)
   lo,hi=np.percentile(x,[1.,99.8])
   def render(im):return png(np.clip((im-lo)*255/(hi-lo),0,255).astype('uint8'))
   q=dict(dataset=ds,name=r['image_id'],material=r['material'],w=x.shape[1],h=x.shape[0],x=render(x),s=render(gaussian_filter(x,1.)),xy=y.round(4).tolist(),pairs=e.tolist())
   for j,tag in enumerate(('unet','starter')):
    ix=2*i+j;rec=values[ix]
    assert rec['detector']==tag and rec['image_id']==r['image_id']
    ids=p[offsets[ix]:offsets[ix+1]]
    status=((ids[e]>=0).all(axis=1)@np.array([1,2])).astype(int)
    assert sum(status==1)==rec['lost']and sum(status==2)==rec['gained']
    q[tag]=dict(status=status.tolist(),**{s:rec[s]for s in ('raw_edges','smooth_edges','lost','gained','shared_edges','raw_f1','smooth_f1','usable','raw_n','smooth_n')})
   catalog[r['image_id']]=q
 assert len(catalog)==114
 (root/'frames-view.json').write_text(json.dumps(catalog,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf8')
if __name__=='__main__':build()
