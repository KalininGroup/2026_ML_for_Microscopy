"""Audit only released grid metadata. Never infer specimen labels from date or morphology."""
from pathlib import Path
import csv, json, hashlib, sys, itertools
from collections import Counter
home=Path(__file__).parent.resolve()
ds=Path(sys.argv[1]) if len(sys.argv)>1 else home.parent/'sem_fastgym_v1'
up=home/'evidence/upstream'
def read(p):return p.read_text(encoding='utf-8-sig')
def csvrows(p):return list(csv.DictReader(read(p).splitlines()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
folds=json.loads(read(up/'configs/folds_cv5.json'))['folds']
vols=csvrows(ds/'volumes.csv')
ids=set(x['volume_id'] for x in vols)
assert len(ids)==len(vols)==40
assert Counter(v for f in folds for v in f['val'])==Counter(ids)
for f in folds:assert not set(f['val'])&set(f['train']) and set(f['val']+f['train'])==ids
out=[];files=[]
for z in vols:
 key=z['volume_id']; n=int(z['grid_size']);h=n//2
 labels=csvrows(ds/key/'dataset_labels.csv')
 offsets={tuple(map(int,(r['iz'],r['ix'],r['iy']))) for r in labels}
 assert offsets==set(itertools.product(range(-h,h+1),repeat=3)) and len(labels)==int(z['n_images'])
 assert {x['filename'] for x in labels}=={z.name for z in (ds/key).glob('*.png')}
 f=next(x for x in folds if key in x['val'])
 overlap=sorted({x['volume_id'] for x in vols if x['acquired_date']==z['acquired_date'] and x['volume_id'] in f['train']})
 files.append(dict(volume=key,manifest_sha256=sha(ds/key/'dataset_labels.csv')))
 out.append(dict(volume=key,date=z['acquired_date'],nominal_mag=z['magnification_x'],fold=f['fold'],n=len(labels),outer=n**3-(n-2)**3,same_day_train=len(overlap),specimen_id='',material_id=''))
for file,tab in [('Map-needed.csv',out),('Image-manifests.csv',files)]:
 with (home/file).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=tab[0].keys());w.writeheader();w.writerows(tab)
summary=dict(volumes=len(out),dates=len(set(x['date'] for x in out)),images=sum(x['n'] for x in out),face=sum(x['outer'] for x in out),mag_missing=sum(not x['nominal_mag'] for x in out),n_val_with_same_day_training=sum(x['same_day_train']>0 for x in out),fold_sha=sha(up/'configs/folds_cv5.json'),verified_specimens=0)
print(summary)
(home/'map-status.json').write_text(json.dumps(summary,indent=2),encoding='utf8')