"""Pre-specified crop, registration-only checks and raw detector passes on Sm-BFO."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
crop=640
guard=64
training='sm_0_0'
def setup():
 import h5py
 from scipy.ndimage import map_coordinates
 from scipy.spatial import cKDTree
 key=lock()
 for k,h in get(root/'Lock.json')['sources'].items():
  if k.startswith('External/'):assert sha(ev/k)==h,k
 ids=dirs('HAADF')
 refs=dirs('UCParameterization')
 assert len(ids)==len(refs)==14 and ids.keys()==refs.keys()
 for f in tab(ex/'index.csv'):assert sha(ex/f['file'])==f['sha256']
 folder=out/'external'
 checks=[]
 for name in sorted(ids):
  with h5py.File(ids[name],'r')as f:
   mat=f['MainImage']
   center=np.array(mat.shape)//2
   xy=center-crop//2
   assert np.all(xy>=0)
   im=mat[xy[0]:xy[0]+crop,xy[1]:xy[1]+crop].astype(float)
   shape=np.array(mat.shape)
  assert im.shape==(crop,crop) and np.isfinite(im).all()
  with h5py.File(refs[name],'r')as f:
   labels=f['xy_atms'][()].reshape(2,-1).T
   idx=f['atmindex'][()].reshape(-1)
  assert np.isfinite(labels).all() and np.isfinite(idx).all()
  # One coordinate per distinct fitted location. Check repeated atom identifiers.
  _,order,inv=np.unique(idx,return_index=True,return_inverse=True)
  agree=np.linalg.norm(labels-labels[order][inv],axis=1).max()
  if agree<=1e-5:
   unique=np.unique(labels[order],axis=0)
  else:unique=np.unique(labels,axis=0)
  pitch=cKDTree(unique).query(unique,k=2)[0][:,1]
  mindist=float(pitch.min())
  # Use only the central window. Coordinates are matrix axes in this operation.
  rc=unique-xy
  inside=rc[((rc>9)&(rc<crop-10)).all(axis=1)]
  assert len(inside)>0,name
  inner=inside[((inside>=guard)&(inside<crop-guard)).all(1)]
  coverage=int((np.histogram2d(*inner.T,bins=4,range=[[guard,crop-guard]]*2)[0]>=8).sum())
  info_pitch=float(np.median(pitch))
  # The first field determines indexing. Never optimize origin separately on test data.
  lo,hi=np.percentile(im,[1,99])
  assert hi>lo
  def contrast(points):
   q=points.T
   def sample(dx,dy):return map_coordinates(im,q+np.array([[dx],[dy]]),order=1,mode='nearest')
   bg=sum(sample(*off)for off in [(0,6),(0,-6),(6,0),(-6,0)])/4
   return float(np.mean(sample(0,0)-bg)/(hi-lo))
  info=dict(id=name,shape='x'.join(str(q)for q in shape),slots=len(labels),unique=len(unique),
   id_count=len(order),id_discrepancy=float(agree),min_sep=mindist,median_pitch=info_pitch,coverage=coverage,crop_sites=len(inside))
  if name==training:
   info['origin0']=contrast(inside)
   info['origin1']=contrast(inside-1.)
   info['axis_swap0']=contrast(inside[:,::-1])
   info['axis_swap1']=contrast(inside[:,::-1]-1.)
   info['originhalf']=contrast(inside-.5)
   info['swap_half']=contrast(inside[:,::-1]-.5)
   vals=[info['origin0'],info['originhalf'],info['origin1']]
   origin=float(np.argmax(vals))*.5
   info['margin']=float(sorted(vals)[-1]-sorted(vals)[-2])
   info['ambiguous']=bool(info['margin']<.001)
   can_align=max(vals)>=0.05+max(0.,info['axis_swap0'],info['axis_swap1'],info['swap_half'])
  assert name==training or 'origin'in locals()
  info['contrast']=contrast(inside-origin)
  info['valid']=bool(agree<=1e-5 and mindist>1 and 5<=info_pitch<=60 and coverage>=12 and len(inside)>=50 and info['contrast']>0.05)
  checks.append(info)
  folder.mkdir(exist_ok=True,parents=True)
  if name==training:continue
  # Matched domain includes the halo. Only raw pairs within the interior are queued.
  with (folder/(name+'.npz')).open('xb') as f:
   np.savez_compressed(f,image=im,rc=rc)
 put(folder/'registration.json',dict(at=stamp(),lock=key,calibration=training,origin=origin,
  aligned=bool(can_align),all_valid=all(x['valid'] for x in checks),records=checks))
 print(checks[0],origin,can_align,[(v['id'],v['valid'])for v in checks],flush=True)

def forward():
 key=lock()
 folder=out/'external'
 info=get(folder/'registration.json')
 assert info['lock']==key and info['aligned'] and info['all_valid']
 import detector,starter_fast
 from scipy import ndimage
 net,device=detector.detector(ev)
 summary=[]
 for f in sorted(folder.glob('sm_*.npz')):
  with np.load(f,allow_pickle=False)as d:x=d['image']
  pred={}
  for k,sigma in enumerate([0.,1.]):
   h=detector.maps(net,device,[x],sigma)[0]
   for tag,rec in [('unet',detector.locate(h)),('starter',starter_fast.predict(x,sigma,4,.25))]:
    pred[tag+str(k)]=np.column_stack((rec['xy'],rec['confidence']))
  p=folder/('points-'+f.stem+'.npz')
  with p.open('xb')as fp:np.savez_compressed(fp,**pred)
  summary.append(dict(id=f.stem,points=sha(p),source=sha(f)))
 assert len(summary)==13
 put(folder/'detector.json',dict(at=stamp(),lock=key,device=str(device),files=summary))
 print(stamp(),'frozen extra predictions',len(summary),flush=True)
if __name__=='__main__':{'setup':setup,'forward':forward}[sys.argv[1]]()
