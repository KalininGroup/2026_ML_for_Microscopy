"""Internal 52-coordinate fit. No seed, device or reference values are accepted."""
from pathlib import Path
from datetime import datetime,timezone
import csv, hashlib,json, time
from ..design import peak_mib
import numpy as np
from .protocol import ROOT,PARAMS,L,D,NAMES,H,Z,DG,DR,LW,G,BUDGET,read,save
from .extract import extract
from .inversion import fit,physical,MU,SIG,SCALE
from .upper import Upper

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def validate(path,verify_pixels=False):
    rows=[json.loads(r) for r in (path/'trace.jsonl').read_text().splitlines()]
    attempts=[json.loads(r) for r in (path/'attempts.jsonl').read_text().splitlines()]
    assert read(path/'done.json')['acquisitions']==len(attempts)==len(rows)<=BUDGET
    lens=np.ones(9);directions=np.zeros(9);dip=np.zeros((5,2));sample=True
    for i,(r,a) in enumerate(zip(rows,attempts),1):
        assert all(r[k]==a[k] for k in a) and r['i']==i
        for command in r['actions']:
            x=command[0];j=command[1]
            if x=='l':
                u=command[2]
                if u!=lens[j]:directions[j]=np.sign(u-lens[j])
                assert 0<=u<=2
                lens[j]=u
            elif x=='d':
                dip[j]=command[2:];assert np.max(abs(dip))<=10
            elif x=='s':sample=j
            else:raise ValueError(x)
        assert np.all(directions==r['branch']) and np.all(lens==r['lens']) and np.all(dip==r['dipole']) and sample==r['specimen']
        if verify_pixels:
            z=np.load(path/('%04d.npz'%i))
            im=np.zeros((4096//r['bin'])**2,np.uint32);im[z['pix']]=z['w']
            assert int(im.sum())==r['counts'] and hashlib.sha256(memoryview(im)).hexdigest()==r['sha256']
    return len(rows)

def report(t,C,n):
    assert np.linalg.eigvalsh(C).min()>0 and len(t)==52
    # One-sigma floor for finite-emittance model errors and local normal approximation.
    # Expressed as fractions of each official scale, separate from current readback.
    floor={Z:.008,LW:.0025,G:.006,H:.020,DG:.0015,DR:.001}
    floors=np.array([floor[k] for n,k in PARAMS])
    floors[[3,7]]=.002
    floors[36]=.05
    floors[15]=.04
    floors[8]=.035
    floors[29]=.005
    floors[33]=.005
    s=np.hypot(SIG*np.sqrt(np.diag(C))*1.12,floors*SCALE)
    s=np.minimum(s,SIG)
    means=physical(t)
    est={};verdict={}
    for j,(name,key) in enumerate(PARAMS):
        est.setdefault(name,{})[key]=[float(means[j]),float(s[j])]
        ratio=s[j]/SCALE[j]
        verdict[NAMES[j]]='well' if ratio<.1 else 'coarse' if ratio<.5 else 'not'
    return dict(acquisitions=n,estimates=est,identifiability=verdict)

def solve(path,out,modes=('ratio','image'),cached=None,detail=False):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    n=validate(path)
    data=extract(path)
    if cached is None:
        a,joint=fit(data,detail)
        C0=joint.post
        quality=dict(n=len(joint.rows),n_au=sum(r['specimen'] for r in joint.rows),
                     nfit=int(joint.res.nfev),cost=float(joint.res.cost),status=joint.res.message)
        save(out/'lower.json',quality)
        with (out/'residuals.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['frame','type','x_sigma','y_sigma','radius_sigma'])
            for q,res in zip(joint.rows,joint.residual):w.writerow([q['i'],q['tag'],*res])
    else:
        raw=np.load(cached)
        a=raw['t']; C0=raw['C']
    np.savez(out/'lower.npz',t=a,C=C0)
    for mode in modes:
        upper=Upper(path,data,a,C0)
        t,C=upper.solve(mode,verbose=detail)
        jsonname=out/(mode+'.json')
        save(jsonname,report(t,C,n))
        np.savez(out/(mode+'.npz'),t=t,C=C)
        save(out/(mode+'_status.json'),dict(model=mode,cost=float(upper.res.cost),nfit=int(upper.res.nfev),
           status=upper.res.message,stages=upper.stages,monitor=upper.hs.tolist(),digest=digest(jsonname)))
        print(mode,'finished',digest(jsonname),round(time.monotonic()-start,2),'sec',flush=True)
    save(out/'timing.json',dict(wall_s=time.monotonic()-start,peak_mib=peak_mib()))
