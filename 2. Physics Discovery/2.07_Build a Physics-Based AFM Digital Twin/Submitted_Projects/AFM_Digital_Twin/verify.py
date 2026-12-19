"""Predict an unseen load from two scans. Run from the repository root."""
import numpy as np
from twin import Settings, scan, separate


def check(cycles, patch=False):
    x=np.arange(96)
    h=.8*np.exp(-((x-31)/9)**2)+.35*np.exp(-((x-72)/6)**2)
    E=np.where((x>=45)&(x<64),2.4,.7)
    adhesion=np.where((x>=45)&(x<64),1.2,.3) if patch else .3
    def measure(load):
        z=scan(h,E,adhesion,Settings(load_nN=load,cycles=cycles))["z_nm"]
        return z-z[0]
    lo,hi=measure(1),measure(4)
    relief=separate(lo,hi,1,4,.3)
    # Interpolate the load coordinate before generating the validation scan.
    w=(2.3**(2/3)-1.3**(2/3))/(4.3**(2/3)-1.3**(2/3))
    pred=lo+w*(hi-lo)
    observed=measure(2)
    rms=lambda x: float(np.sqrt(np.mean(x**2)))
    return np.array([rms(pred-observed),rms(lo-h),rms(relief-h)])


if __name__=="__main__":
    print("cycles  variable_adhesion  prediction_RMSE  low_RMSE  relief_RMSE (nm)")
    for n,patch in [(16,False),(2,False),(16,True)]:
        print(n,patch,*[round(v,6) for v in check(n,patch)])
