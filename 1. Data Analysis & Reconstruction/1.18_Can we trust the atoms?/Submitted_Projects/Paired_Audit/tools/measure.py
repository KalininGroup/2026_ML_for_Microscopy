"""Label-free peak measurements for one raw 2D STEM field.

Usage from the root: python -m tools.measure [input.npy|field.npz] --out reproduction/field
The sample defaults to experimental image 00000. Only the image array is accessed.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import bootstrap_paths
from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
from atoms_challenge.baseline import predict
from atoms_challenge.metrics import match_coordinates
from study.model import detector,design,readout
from study.pipeline import audit_source,sha
from tools.window import smaller_maxima

ROOT=bootstrap_paths.ROOT
SAMPLE=ROOT/'demo/experimental/images/particlelocseg-experimental-00000-original.npz'
WEIGHTS=ROOT/'results/pilot/readout.json'
WEIGHT_SHA='43606f452e4d19e4bb655b3293b123d0dcc0212af2c5840847047459beef4e0c'
def image_only(path):
    if path.suffix.casefold()=='.npy':
        a=np.load(path,allow_pickle=False)
    elif path.suffix.casefold()=='.npz':
        with np.load(path,allow_pickle=False) as data:a=data['image']
    else:
        raise ValueError('Specify a .npy or an .npz containing image.')
    if a.ndim!=2 or a.dtype.kind not in 'fui' or not a.size or not np.isfinite(a).all():
        raise ValueError('Expected a non-empty, finite, real numeric 2D array.')
    return a.astype(np.float64)

def measure(image):
    if sha(WEIGHTS)!=WEIGHT_SHA:raise ValueError('Unrecognized readout file.')
    model=json.loads(WEIGHTS.read_text(encoding='utf-8-sig'))['models']
    r=detector(image)
    g=predict(image,sigma=1.,min_distance=4,threshold=.25)
    p=r['xy'];q=g['xy']
    features=design(r)
    scores={}
    for arm in ('patch','pixelflow'):
        m=model[arm]
        scores[arm]=readout(features[:,:len(m['coefficients'])],m)
    # This alignment is between two detector outputs. No annotations enter this function.
    pairs,dist=match_coordinates(p,q,2.)
    contacts={int(i):(int(j),float(d)) for (i,j),d in zip(pairs,dist)}
    used={j for j,_ in contacts.values()}
    def point(i,j,d,status):
        raw=(*p[i],scores['patch'][i],scores['pixelflow'][i]) if i!='' else ('','','','')
        sm=tuple(q[j]) if j!='' else ('','')
        return (status,i,*raw,j,*sm,d)
    changes=[]
    for i in range(len(p)):
        if i in contacts:
            j,d=contacts[i]
            changes.append(point(i,j,d,'aligned'))
        else:changes.append(point(i,'','','raw_only'))
    for j in range(len(q)):
        if j not in used:changes.append(point('',j,'','smoothed_only'))
    confidences={'starter':float(r['image_confidence']),'gaussian':float(g['image_confidence'])}
    confidences.update({k:float(v.mean()) if len(v) else 0. for k,v in scores.items()})
    info={'shape_yx':list(image.shape),'xy_units':'pixels, zero-origin column then row',
          'detections':len(p),'smoothed_detections':len(q),'aligned':len(pairs),
          'raw_only':len(p)-len(pairs),'smoothed_only':len(q)-len(pairs),
          'mean_displacement_px':float(dist.mean()) if len(dist) else None,
          'median_displacement_px':float(np.median(dist)) if len(dist) else None,
          'default':'starter','image_ranking_scores':confidences,'readout_sha256':WEIGHT_SHA,
          'interpretation':'Output-to-output pairs within 2 px. A change does not establish error or a physical defect. Ranking scores are uncalibrated.'}
    arms={k:(p,v) for k,v in scores.items()}
    arms.update(starter=(p,r['confidence']),gaussian=(q,g['confidence']))
    return info,arms,changes
def save(image,identifier,out):
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use an empty output directory.')
    info,arms,changes=measure(image)
    out.mkdir(exist_ok=True,parents=True)
    for k,(xy,c) in arms.items():
        score=info['image_ranking_scores'][k]
        with (out/(k+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f)
            w.writerow(('image_id','x','y','confidence','image_confidence'))
            if not len(xy):w.writerow([identifier,'','','',score])
            for (x,y),v in zip(xy,c):w.writerow([identifier,float(x),float(y),float(v),score])
    with (out/'changes.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(('status','raw_id','raw_x','raw_y','patch','pixelflow','smoothed_id','smoothed_x','smoothed_y','displacement_px'))
        w.writerows(changes)
    y,x=np.nonzero(smaller_maxima(image))
    with (out/'window_check.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(('x_grid','y_grid'))
        writer.writerows(zip(x,y))
    info['window_check']={'grid_sites':len(x),'purpose':'Raw 3x3 maxima suppressed by the 9x9 window. Grid sites may be noise or plateaus. No detections are added.'}
    info['image_id']=identifier
    (out/'measurement.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return info
def main():
    p=argparse.ArgumentParser(description='Measure a STEM image before and after smoothing, without labels.')
    p.add_argument('input',type=Path,nargs='?',default=SAMPLE)
    p.add_argument('--out',type=Path,default=Path('reproduction/field'))
    opt=p.parse_args()
    audit_source()
    im=image_only(opt.input)
    print(json.dumps(save(im,opt.input.stem,opt.out),indent=2,allow_nan=False))
if __name__=='__main__':main()
