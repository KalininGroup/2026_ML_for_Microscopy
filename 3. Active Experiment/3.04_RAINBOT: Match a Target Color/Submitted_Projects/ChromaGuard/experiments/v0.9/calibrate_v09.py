"""Offline chart calibration. Inputs are measured sRGB values AFTER v0.3 correction.
No recipe IDs, well lookup, or competition images required. Never modifies v0.3.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000

FIELDS=['session','split','patch','observed_r','observed_g','observed_b','reference_r','reference_g','reference_b','clipped_fraction']
def linear(a):
    x=np.asarray(a,dtype=float)/255
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def encode(x):
    x=np.clip(x,0,1)
    return 255*np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
def err(a,b):
    return deltaE_ciede2000(rgb2lab(np.asarray(a).reshape(-1,1,3)/255),rgb2lab(np.asarray(b).reshape(-1,1,3)/255)).ravel()
def measure(a,b):
    e=err(a,b)
    return {'n':len(e),'mean_deltaE00':float(e.mean()),'median_deltaE00':float(np.median(e)),'p95_deltaE00':float(np.percentile(e,95))}
def load(path):
    with open(path,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f); rows=list(reader)
        if not set(FIELDS)<=set(reader.fieldnames or []): raise ValueError('CSV must contain '+','.join(FIELDS))
    if not rows: raise ValueError('No measured rows. Populate the template with actual chart measurements first.')
    out=[]; seen=set(); sessions={}; refs={}
    for r in rows:
        session=r['session'].strip(); patch=r['patch'].strip(); split=r['split'].strip().lower()
        if not session or not patch or split not in ('train','test'): raise ValueError('Each row needs session, patch, and train/test split')
        if sessions.setdefault(session,split)!=split: raise ValueError('Session leakage: '+session)
        if (session,patch) in seen: raise ValueError('Duplicate session/patch; assign separate session IDs to separate captures')
        seen.add((session,patch))
        o=np.array([float(r['observed_'+c]) for c in 'rgb']); t=np.array([float(r['reference_'+c]) for c in 'rgb']); clip=float(r['clipped_fraction'])
        if not np.isfinite(np.r_[o,t,clip]).all() or np.any(np.r_[o,t]<0) or np.any(np.r_[o,t]>255) or not 0<=clip<=1: raise ValueError('RGB 0..255, clipping fraction 0..1 required')
        if not np.allclose(refs.setdefault(patch,t),t,atol=.01): raise ValueError('Inconsistent target for '+patch)
        out.append((session,split,patch,o,t,clip))
    return out

def fit(rows):
    train=[r for r in rows if r[1]=='train']; test=[r for r in rows if r[1]=='test']
    if len({r[0] for r in train})<3 or len({r[0] for r in test})<2: raise ValueError('Need >=3 separate training sessions and >=2 untouched test sessions')
    if any(len({r[2] for r in group})<9 for group in (train,test)): raise ValueError('Need >=9 distinct known patches in each split; 24 recommended')
    clean=[r for r in train if r[5]<=.01 and np.max(r[3])<250 and np.min(r[3])>2]
    if len({r[2] for r in clean})<9 or len({r[0] for r in clean})<3: raise ValueError('Too few usable, unclipped training patches/sessions; adjust acquisition')
    x=linear([r[3] for r in clean]); y=linear([r[4] for r in clean]);
    if np.linalg.matrix_rank(x)<3 or np.linalg.cond(x)>100: raise ValueError('Reference colours poorly conditioned; use a diverse chart')
    # Equal weight per session; ridge toward identity, not arbitrary colour compression.
    counts={s:sum(r[0]==s for r in clean) for s in {r[0] for r in clean}}
    w=np.array([1/counts[r[0]] for r in clean]); w/=w.sum()
    reg=.005
    m=np.linalg.solve(x.T@(w[:,None]*x)+reg*np.eye(3),x.T@(w[:,None]*y)+reg*np.eye(3))
    def assess(group):
        o=np.stack([r[3] for r in group]); t=np.stack([r[4] for r in group]); pred=encode(linear(o)@m)
        return {'baseline':measure(o,t),'calibrated':measure(pred,t),'input_clipped_patches':int(sum(r[5]>.01 or np.max(r[3])>=250 for r in group))}
    per={s:assess([r for r in test if r[0]==s]) for s in sorted({r[0] for r in test})}
    overall=assess(test)
    passed=all(v['calibrated']['mean_deltaE00']<v['baseline']['mean_deltaE00'] for v in per.values()) and overall['calibrated']['mean_deltaE00']<=.95*overall['baseline']['mean_deltaE00'] and overall['calibrated']['p95_deltaE00']<=overall['baseline']['p95_deltaE00']
    return {'matrix_row_vector':m.tolist(),'train_rows_used':len(clean),'train_rows_total':len(train),'test_rows':len(test),'test_by_session':per,'test_overall':overall,'chart_gate_passed':bool(passed),'warning':'Chart accuracy only; independent liquid/robot validation required. Not approved for competition upload.'}

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('template'); t.add_argument('--out',type=Path,default=Path('measurements.csv'))
    f=sub.add_parser('fit'); f.add_argument('csv',type=Path); f.add_argument('--out',type=Path,default=Path('calibration_report.json'))
    a=sub.add_parser('apply'); a.add_argument('report',type=Path); a.add_argument('image',type=Path); a.add_argument('output',type=Path)
    args=p.parse_args()
    if args.command=='template':
        with args.out.open('x',newline='',encoding='utf-8') as f: csv.writer(f).writerow(FIELDS)
        print('Empty measurement template:',args.out)
    elif args.command=='fit':
        report=fit(load(args.csv)); args.out.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
    else:
        r=json.loads(args.report.read_text());
        if not r['chart_gate_passed']: p.error('Chart validation failed; no application permitted')
        if args.image.resolve()==args.output.resolve(): p.error('Refusing to overwrite input')
        im=np.array(Image.open(args.image).convert('RGB')); m=np.array(r['matrix_row_vector']); out=np.rint(encode(linear(im)@m)).astype(np.uint8); Image.fromarray(out).save(args.output); print('Experimental corrected image:',args.output)
if __name__=='__main__': main()
