"""Numerical parity of every loss for a reduced, otherwise identical search."""
from pathlib import Path
import numpy as np
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from registered import Geometry
from analyze_factorial import train_dir
from generate_profiles import write
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    a=parser.parse_args()
    import cupy as cp
    report=[]
    for field in ('zoom','bias33'):
        src=train_dir(a.root,field)/'r000'
        S=np.load(src/'survey.npy',mmap_mode='r')
        T=np.load(src/'target.npy',mmap_mode='r')
        for log in (False,True):
            geo=Geometry(field,base=.65,blur=(1.65,),compact=True,log=log,degree=2 if log else 1)
            idx=np.array([0,95])
            X=S[idx//8];Y=T[idx]
            ref=geo.reference(X,Y)
            for device in map(int,a.devices.split(',')):
                with cp.cuda.Device(device):
                    z=geo.cuda(X,Y)
                    val=geo.reduce(z,cp)
                    tab=cp.asnumpy(z)
                err=float(np.abs(ref-tab).max())
                np.testing.assert_allclose(val[:,:4],geo.reduce(ref,np)[:,:4],rtol=0,atol=1.e-5)
                assert err<1.e-5
                report.append(dict(field=field,log=log,gpu=device,n=ref.size,max_error=err,score=val[:,0].tolist()))
                print(report[-1],flush=True)
    write(a.out,report)
if __name__=='__main__':main()
