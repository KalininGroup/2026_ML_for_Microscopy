"""Run on the excluded registration field and ideal lattices only. No detector outcomes."""
from pathlib import Path
import numpy as np,h5py,sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
from template import layout
from propose import nearest
def evaluate(x,rows):
    probes=nearest(x,np.arange(len(x)),4)
    d=[]
    centers=rows[:,4]
    corners=np.sort(rows[:,:4],axis=1)
    for sym,factor in [(False,.25),(True,.25),(True,.40),(True,.50)]:
        hit,v,m=layout(x,probes,factor,sym)
        sel=hit[centers]
        returnable=(sel>=0).all(1)
        good=(np.sort(sel,axis=1)==corners).all(1)
        d.append([int(returnable.sum()),int(good.sum()),int(np.sum(returnable&~good))])
    return dict(n=len(rows),scores=d)
def run(source):
    im=source/'Sm_0_0_HAADF.h5';lab=source/'Sm_0_0_UCParameterization.h5'
    with h5py.File(im,'r')as f:corner=np.array(f['MainImage'].shape)//2-320
    with h5py.File(lab,'r')as f:
        q=f['xy_atms'][()].transpose(2,1,0)
        assert np.allclose(q[:,4]-q[:,:4].mean(1),-f['Pxy'][()].T)
    q=q-corner-1
    x=np.unique(q[((q>=0)&(q<640)).all(2)][:,::-1],axis=0)
    lookup={tuple(t):i for i,t in enumerate(x)}
    inner=q[((q>=64)&(q<576)).all((1,2))][:,:,::-1]
    units=np.array([[lookup[tuple(t)]for t in row]for row in inner])
    disp=norm(inner[:,4]-inner[:,:4].mean(1))
    summary=dict(sha=[H(im),H(lab)],methods=['pooled25','symmetric25','symmetric40','symmetric50'],
        columns=['returned','correct','wrong'],median_shift_px=float(np.median(disp)),
        calibration=evaluate(x,units),artificial={})
    for dx in [0.,2.,3.,4.,5.,6.]:
        n=22
        corners=np.array([[26*i+38,26*j+38]for i in range(n+1)for j in range(n+1)])
        starts=np.array([i*(n+1)+j for i in range(n)for j in range(n)])
        mid=corners[starts]+[13.+dx,13.]
        pts=np.vstack((corners,mid))
        units=np.column_stack((starts,starts+1,starts+n+2,starts+n+1,len(corners)+np.arange(len(mid))))
        summary['artificial'][str(dx)]=evaluate(pts,units)
    print(summary)
    save(here/'Calibration.json',summary)
if __name__=='__main__':run(Path(sys.argv[1]))