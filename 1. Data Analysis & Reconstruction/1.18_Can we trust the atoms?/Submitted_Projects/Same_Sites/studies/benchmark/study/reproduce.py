"""Copy only locked code, then reconstruct inputs from separately supplied published originals."""
from pathlib import Path
import sys,os,shutil,csv,hashlib,json,gc
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
os.environ['HDF5_PLUGIN_PRELOAD']='::'
from atoms_challenge.prepare import particlelocseg,wei,WEI_AUDITED_SHA256
from atoms_challenge.data import save_dataset
from index import sha
if not __debug__:raise SystemExit('Run with assertions enabled')
base=Path(sys.argv[1]).resolve();new=Path(sys.argv[2]).resolve()
if new.exists():raise FileExistsError('Specify a new, empty destination name')
ev=new/'evidence';study=new/'study'
lock=json.loads((root/'lock.json').read_bytes())
files=dict(lock['files']);files['lock.json']=sha(root/'lock.json')
for nm,h in files.items():
 if not (root/nm).resolve().is_relative_to(root)or sha(root/nm)!=h:raise RuntimeError('Lock differs '+nm)
for nm in files:
 p=study/nm;p.parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(root/nm,p)
for nm in ('weights_localization_model.pth','ParticleLocSeg/models.py'):
 expected=json.loads((root/'Checkpoint.json').read_bytes())['sha256'if 'pth'in nm else 'model_code']
 raw=(base/nm).read_bytes()
 if nm.endswith('.py') and hashlib.sha256(raw).hexdigest()!=expected:
  raw=raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
 assert hashlib.sha256(raw).hexdigest()==expected,nm
 dst=ev/nm;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)
particlelocseg(base/'experimental_test_set.pkl',ev/'atoms-exp')
gc.collect()
particlelocseg(base/'simulated_SSIM_test_set.pkl',ev/'atoms-ladder',kind='ladder',allow_large=True)
gc.collect()
w=base/'wei_atom.h5'
assert sha(w)==WEI_AUDITED_SHA256
wei(w,ev/'Transfer/Wei-94',WEI_AUDITED_SHA256)
import h5py
with h5py.File(w,'r')as f:
 keys=[str(i).zfill(4)for i in range(145,155)]
 save_dataset([dict(image_id='view-'+i,group_id='wei-displayed-one-scene',split='test',domain='experimental',
  noise_level=i,pixel_size_nm=.01095,source='doi:10.18126/E73H-3W6N',image=f['imgs'][i][()],xy=f['coords'][i][()])for i in keys],
  ev/'Wei-blur',{'source':'Separate one-scene stress series'})
# The locked index, not a new random split, drives run.py.
import numpy as np
with (study/'index.csv').open(encoding='utf8')as f:
 items=list(csv.DictReader(f))
for row in items:
 with np.load(ev/row['file'],allow_pickle=False)as data:
  for field,key in [('image','input_hash'),('xy','reference_hash')]:
   assert hashlib.sha256(data[field].tobytes()).hexdigest()==row[key],row['image_id']
print(len(items),'verified. Run',study/'run.py','in the pinned inference environment.')
