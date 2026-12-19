"""Post hoc coordinate consistency check. Reuse existing noiseless images only.
Swap rows and columns before inference, then put the probability map back
before localization. A transpose-equivariant readout would agree exactly.
No adjustment of the original method, model, scoring radius or primary result.
"""
import os,sys,hashlib,csv
from pathlib import Path
import numpy as np
wd=Path(__file__).resolve().parent
os.environ.setdefault("ASROOT",str(wd.parent))
os.environ.setdefault("STEM_SIM",str(wd/"results"))
sys.path.insert(0,str(wd))
import read as r
def main():
 net,dev=r.detector.detector(Path(os.environ["STEM_WEIGHTS"]))
 tiles={}
 for f in r.out.glob("scene*.npz"):
    with np.load(f) as q:tiles[tuple(q["settings"])]=q["image"]
 results=[]
 with (r.out/"phase.csv").open()as f:
    archive={(a['scene'],a['axis'],int(a['phase']),a['method']):float(a['raw']) for a in csv.DictReader(f) if a['peak']=='0' and a['pm']=='10' and a['pixel']=='15.625' and a['scene'] in ('Ti','column')}
 for whole,scene in enumerate(('Ti','column')):
    for axis,ax in enumerate('xy'):
        for phase in range(4):
            pix=r.pixel[0]
            y,x=np.indices((160,160));rng=np.random.default_rng(1181600+phase+8*axis)
            origin=79.5+rng.uniform(-.5,.5,2)
            u,v=(x-origin[0])*pix/r.a,(y-origin[1])*pix/r.a
            images=[]
            ds=[0,-5,5,-10,10,-20,20]
            for d in ds:
                a=r.fourier(tiles[d,axis if d else 0,whole if d else 0,0,0],u,v)
                images.append(np.maximum(0,a)/a.max())
            for swap in (False,True):
                inputs=[z.T.copy() if swap else z for z in images]
                probs=r.detector.maps(net,dev,inputs,0)
                for method in ('unet','fit'):
                    meas=[]
                    for i in (3,4):
                        if method=='unet':
                            pts=r.detector.locate(probs[i].T if swap else probs[i])['xy']
                        else:
                            pts=r.gaussian(inputs[i])
                            if swap:pts=pts[:,::-1]
                        meas.append(r.score(pts,r.refs(ds[i],axis,origin,pix),pix)[:,axis])
                    value=(meas[1]-meas[0])/20
                    assert np.isfinite(value).all()
                    if not swap:assert abs(value.mean()-archive[scene,ax,phase,method])<1e-6
                    results.append(dict(scene=scene,axis=ax,phase=phase,readout=method,transpose=int(swap),cells=len(value),gain=value.mean()))
 with (r.out/"orientation.csv").open("w",newline="")as f:
    writer=csv.DictWriter(f,fieldnames=results[0]);writer.writeheader();writer.writerows(results)
 for sc in ('Ti','column'):
    for method in ('unet','fit'):
        for swap in (0,1):
            print(sc,method,swap,*[round(np.median([i['gain'] for i in results if (i['scene'],i['axis'],i['readout'],i['transpose'])==(sc,ax,method,swap)]),6)for ax in 'xy'])
if __name__=="__main__":main()
