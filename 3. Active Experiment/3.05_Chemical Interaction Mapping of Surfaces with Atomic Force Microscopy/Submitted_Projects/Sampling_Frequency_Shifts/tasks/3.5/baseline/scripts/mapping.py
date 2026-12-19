import numpy as np
import h5py
from scipy.interpolate import RegularGridInterpolator
from scipy.integrate import cumulative_trapezoid

with h5py.File("dl/zenodo/CoPc_Current_FrequencyShift_clean.h5") as f:
    z = f["z"][::50]
    df = f["FrequencyShift"][80:121,80:121,::50].astype(float)
grid = np.indices(df.shape).reshape(3,-1).T
sample = (slice(None,None,2),slice(None,None,2),slice(None,None,2))
axes = [np.arange(n)[s] for n,s in zip(df.shape,sample)]
pred = RegularGridInterpolator(axes,df[sample])(grid).reshape(df.shape)
held = np.ones(df.shape,bool)
held[sample] = False
def integrate(a):
    return cumulative_trapezoid(a[...,::-1],z[::-1],axis=-1,initial=0)[...,::-1]
def contrast(a):
    # Small-amplitude limit, common lateral mean as background.
    return integrate(integrate(a-a.mean((0,1),keepdims=True)))
err = (pred-df)[held]
ref = contrast(df)
print(f"shape={df.shape} sampled={df[sample].size}/{df.size} heldout={err.size}",
      f"df_RMSE_Hz={np.sqrt(np.mean(err**2)):.6f}",
      f"potential_contrast_relative_L2={np.linalg.norm(contrast(pred)-ref)/np.linalg.norm(ref):.6f}")
