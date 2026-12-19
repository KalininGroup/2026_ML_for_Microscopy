"""Reference side only. Read released targets for the requested partition."""
import argparse,csv,json
from concurrent.futures import ProcessPoolExecutor
from features import inventory,split,ROOT,SEM
import tifffile as tif
import numpy as np

def reference(record):
    ds,case,image,paths,group=record
    assert ds!='sem'
    return next((image.parent.parent/'sample_groundtruth').glob(case+'_gt.tif*'))

def evaluate_volume(record):
    ds,case,image,paths,group=record
    out=ROOT/'cache/targets'/ds/(case+'.json')
    out.parent.mkdir(exist_ok=True,parents=True)
    truth=tif.imread(reference(record),maxworkers=1)
    target=truth!=0
    size=int(np.count_nonzero(target))
    scores={}
    for k,path in paths.items():
        inter=0;area=0
        with tif.TiffFile(path) as f:
            assert f.series[0].shape==target.shape
            for z in range(0,len(target),16):
                m=np.stack([page.asarray() for page in f.pages[z:z+16]])!=0
                area+=int(np.count_nonzero(m)); inter+=int(np.count_nonzero(m&target[z:z+len(m)]))
        scores[k]=2*inter/(size+area) if size+area else 1.
    out.write_text(json.dumps(scores))

def evaluate(stage,jobs,modality):
    records=[r for r in inventory().values() if split(r[0],r[1],r[-1])==stage]
    if modality in ('all','3d'):
        with ProcessPoolExecutor(jobs) as pool:
            list(pool.map(evaluate_volume,(r for r in records if r[0]!='sem')))
    if modality in ('all','sem'):
        allowed={r[1] for r in records if r[0]=='sem'}
        out=ROOT/'cache/targets/sem';out.mkdir(exist_ok=True,parents=True)
        with (SEM/'key.csv').open() as f:
            for r in csv.DictReader(f):
                if r['image_id'] in allowed:
                    scores={k:int(r[k]=='proofread') for k in 'ABCD'}
                    assert sum(scores.values())==1
                    (out/(r['image_id']+'.json')).write_text(json.dumps(scores))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','reserved'])
    p.add_argument('--modality',choices=['3d','sem','all'],default='all');p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args();evaluate(a.stage,a.jobs,a.modality)
