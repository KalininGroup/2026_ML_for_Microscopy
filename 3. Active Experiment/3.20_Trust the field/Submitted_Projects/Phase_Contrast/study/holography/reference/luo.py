"""Registration sensitivity on the exact Luo vacuum pairs. No quantitative report."""
from pathlib import Path
import sys, os, csv, math, json, statistics, hashlib, io, argparse
import numpy as np
from PIL import Image
from .. import starter

MANIFEST='d5fc9b8b2f6ab6f03378c156e4b3cb59b9d1d44123640cfdd994e72fbed19041'
CORE='520d15fdea0b31673fbce53ea9e921e278db91590daf9a5ad779df714403c41f'
GROUPS=('Counting-dose10','Counting-dose20','Linear-dose10','Linear-dose20')
RADII=(1,2,4,8)
ORIGINS=[(0,0)]+[(dy*d,dx*d) for d in range(1,9) for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]]
TOL=.030
METRICS=('max_change_rad','half_range_rad','phase_rms_rad','gradient_rms_rad_px','gradient_peak_rad_px')

def sha(b):return hashlib.sha256(b).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)

def manifest(root):
    check(sha(Path(starter.__file__).read_bytes())==CORE,'starter.py changed')
    path=root/'manifest.json'
    check(not path.is_symlink(),'manifest must be a regular file')
    b=path.read_bytes()
    check(sha(b)==MANIFEST,'Expected the pinned Luo manifest')
    doc=json.loads(b)
    check(doc['archive_md5']=='ed00d823c67b175900d57e94dfe75abc','archive identity')
    files={row['path']:row for row in doc['files']}
    pairs=doc['pairs']
    check((len(files),len(pairs),len(doc['unpaired']))==(78,38,2),'wrong roster')
    check(len({(p['group'],p['exposure_label']) for p in pairs})==38,'duplicate pair')
    check(set(p['group'] for p in pairs)==set(GROUPS),'unexpected detector groups')
    used=set()
    for p in pairs:
        for k in ('object','reference'):
            name=p[k];f=files[name]
            check(name not in used and f['role']==k and all(f[j]==p[j] for j in ('group','exposure_label')),'incorrect pairing')
            used.add(name)
    check(set(files)-used==set(a['reference'] for a in doc['unpaired']),'unpaired mismatch')
    return files,pairs

def read(root,name,files):
    path=root/name
    check(path.resolve().is_relative_to(root) and not path.is_symlink() and path.is_file(),'invalid data path')
    content=path.read_bytes()
    check(sha(content)==files[name]['sha256'],'input digest mismatch')
    with Image.open(io.BytesIO(content)) as im:
        check(im.format=='TIFF' and im.size==(512,512) and im.n_frames==1,'TIFF layout')
        a=np.asarray(im)
        check(a.dtype.kind=='f' and a.dtype.itemsize==4 and a.shape==(512,512),'float32 image required')
        a=a.astype(float)
    check(np.isfinite(a).all() and a.mean()>0,'invalid detector image')
    return a

def carrier(ref):
    # Same search as the starter public.py, radius 20, strictly positive kx.
    spec=abs(np.fft.fftshift(np.fft.fft2(ref-ref.mean())))
    y,x=np.indices(ref.shape)-256
    scores=np.where(((y*y+x*x)>400)&(x>0),spec,0.)
    check(scores.max()>0,'no non-DC reference peak')
    j=np.unravel_index(np.argmax(scores),scores.shape)
    return int(y[j]),int(x[j])

def unwrap_crop(a,b,dy,dx):
    # No circular displacement. Keep one shared object coordinate domain.
    x=a[8:504,8:504]*np.conj(b[8+dy:504+dy,8+dx:504+dx])
    phase=np.unwrap(np.unwrap(np.angle(x),axis=0),axis=1)
    return phase-phase.mean()

def contrast(p):
    # Coordinates in the original 512-square frame, adjusted for the 8-pixel crop.
    return p[162:333,312:440].mean()-p[162:333,56:184].mean()

def diagnostics(p,center):
    d=p-center
    interior=d[8:-8,8:-8]
    y=(d[9:-7,8:-8]-d[7:-9,8:-8])*.5
    x=(d[8:-8,9:-7]-d[8:-8,7:-9])*.5
    check(interior.shape==y.shape==x.shape==(480,480),'wrong gradient support')
    values=(float(contrast(p)-contrast(center)),float(np.sqrt(np.mean(interior**2))),
            float(np.sqrt(np.mean(x*x+y*y))),float(max(np.abs(x).max(),np.abs(y).max())))
    check(all(math.isfinite(v) for v in values),'nonfinite change')
    return dict(zip(('change_rad',*METRICS[2:]),values))

def pair_readout(obj,ref,ident):
    ky,kx=carrier(ref)
    a,_=starter.sideband_wave(obj,(ky,kx),12)
    b,_=starter.sideband_wave(ref,(ky,kx),12)
    baseline=unwrap_crop(a,b,0,0)
    full=starter.reconstruct(obj,ref,(ky,kx),12)
    delta0=float(abs(contrast(baseline)-starter.measurement(full.phase)))
    residual=baseline-full.phase[8:504,8:504]
    piston=float(np.max(np.abs(residual-residual.mean())))
    check(math.isfinite(delta0) and math.isfinite(piston),'branch comparison failed')
    meta=dict(**ident,ky=ky,kx=kx,crop_contrast_change_rad=delta0,crop_map_max_rad=piston,
              crop_contrast_flag=delta0>1e-8,decision='withhold')
    rows=[]
    for dy,dx in ORIGINS:
        current=baseline if not (dy or dx) else unwrap_crop(a,b,dy,dx)
        rows.append(dict(**meta,dy=dy,dx=dx,**diagnostics(current,baseline)))
    issues=[]
    for r in RADII:
        chosen=[t for t in rows if abs(t['dx'])+abs(t['dy'])<=r]
        check(len(chosen)==4*r+1,'offset count')
        z=[t['change_rad'] for t in chosen]
        largest=max(abs(v) for v in z)
        half=.5*(max(z)-min(z))
        check(0<=half<=largest+1e-13,'range error')
        issues.append(dict(**meta,radius_px=r,offsets=len(z),max_change_rad=largest,half_range_rad=half,
                           centered_exceeds=largest>TOL,half_range_exceeds=half>TOL,
                           **{k:max(t[k] for t in chosen) for k in METRICS[2:]}))
    return rows,issues

def aggregate(pairs):
    for r in RADII:
        for group in ('all',*GROUPS):
            pool=[p for p in pairs if p['radius_px']==r and (group=='all' or p['group']==group)]
            counts={k:sum(p[k] for p in pool) for k in ('crop_contrast_flag','centered_exceeds','half_range_exceeds')}
            record=dict(group=group,radius_px=r,pairs=len(pool),recorded_frames=2*len(pool),new_frames=0,withheld=len(pool),**counts)
            for k in METRICS:
                v=[p[k] for p in pool]
                record['median_'+k]=statistics.median(v)
                record['max_'+k]=max(v)
            yield record

def export(p,records):
    with p.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def run(root,out,guard):
    root=root.resolve(strict=True)
    files,pairs=manifest(root)
    rows=[];summaries=[]
    for i,p in enumerate(pairs):
        guard()
        a,b=[read(root,p[k],files) for k in ('object','reference')]
        offsets,scales=pair_readout(a,b,dict(group=p['group'],exposure_label=p['exposure_label']))
        rows.extend(offsets);summaries.extend(scales)
        if (i+1)%5==0: print('processed pairs',i+1,flush=True)
    guard()
    result=list(aggregate(summaries))
    check((len(rows),len(summaries),len(result))==(1254,152,20),'incomplete fixed design')
    export(out/'offsets.csv',rows)
    export(out/'pairs.csv',summaries)
    export(out/'summary.csv',result)
    status=dict(authorization=False,decision='withhold',source=MANIFEST,pairs=38,recorded_frames=76,
                unpaired_references=2,new_frames=0,unique_offsets_per_pair=33,
                reason='Spatial sensitivity on one measured pair per condition, no independent reference or phase truth.')
    with (out/'interpretation.json').open('x') as f:json.dump(status,f,indent=2)
