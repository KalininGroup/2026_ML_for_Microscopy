"""Save only the fixed illustrative cases using the original frame and archived predictions."""
import sys
from pathlib import Path
import numpy as np
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as e
from validate import check,data,rows,read,sha,save,baseline,metrics
from measure import points,assign,graph
def extract(run,kind,dest):
    src=run/(kind+'-frames')
    root=run/kind
    dest.mkdir(exist_ok=False,parents=True)
    spec=read(root/'metrics.json')
    ids=spec['examples']
    entries={r['image_id']:r for r in data.read_manifest(src,'test')}
    scores={r['image_id']:r for r in rows(root/'frames.csv')}
    import csv
    predictions=defaultdict(list)
    with (root/'predictions.csv').open(newline='') as f:
        for q in csv.DictReader(f):
            if q['image_id'] in ids:predictions[q['image_id'],q['method']].append(q)
    records=[]
    for j,key in enumerate(ids):
        row=entries[key]
        z=scores[key]
        im,ref=data.read_sample(src,row)
        a,b=[points(predictions[key,tag]) for tag in ('raw','gaussian')]
        rb,errors,_,_=assign(b,ref)
        edges,length=graph(ref)
        matches,_=metrics.match_coordinates(a,b,2.)
        paired=np.zeros(len(b),bool)
        paired[matches[:,1]]=True
        lo,hi=np.percentile(im,[1,99])
        sm=baseline.gaussian_filter((im-lo)/max(1e-12,hi-lo),1)*max(1e-12,hi-lo)+lo
        label=('Scene '+row['group_id'][-5:].lstrip('0')+' / '+row['noise_level'][-2:]) if kind=='ladder' else 'Frame '+row['group_id'][-2:]
        check((rb[edges]>=0).all(axis=1).sum()==int(z['smooth_edges']),'case mismatch')
        f=dest/f'case-{j}.npz'
        np.savez_compressed(f,im=im,sm=sm,xy=ref,a=a,b=b,rb=rb,edges=edges,paired=paired,label=label,
            raw_f1=float(z['raw_f1']),f1=float(z['f1']),score=float(z['agreement']))
        records.append(dict(image_id=key,case=j,sha256=sha(f),source='https://doi.org/10.5281/zenodo.10887716',license='CC BY 4.0'))
    save(dest/'cases.json',records)
if __name__=='__main__':
    root=Path(sys.argv[1])
    for name in ('ladder','experimental'):extract(root,name,root/name/'cases')
