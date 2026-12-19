"""Finite-window boundary sensitivity for frequency shift inversion (SI)."""
import csv
from pathlib import Path
import h5py
import numpy as np
from scipy.constants import electron_volt
import physics

METHODS = ("truncate", "exponential", "power")
MEV = electron_volt/1000


def invert_tail(z_m, df_hz, f0_hz, amplitude_m, k_n_m, *,
                method="exponential", inverter=physics.invert):
    """Append a modelled tail over two scan spans, then crop. Batch large volumes."""
    if method not in METHODS:
        raise ValueError("unknown far-field model")
    z = np.asarray(z_m, float)
    df = np.asarray(df_hz, float)
    params = f0_hz, amplitude_m, k_n_m
    n,h = physics._grid(z,*params)
    if n < 5 or df.ndim < 1 or df.shape[-1] != n or not np.isfinite(df).all():
        raise ValueError("need at least five finite, uniformly spaced samples")
    if method == "truncate":
        return inverter(z,df,*params)
    m = max(3, (n-1)//5+1)
    tail = df[..., -m:]
    scale = np.max(np.abs(df),axis=-1)
    valid = (np.all(tail<0,axis=-1) | np.all(tail>0,axis=-1))
    valid &= np.abs(tail[..., -1]) > 1e-12*scale
    x = z[-m:]-z[-m:].mean()
    slope = -np.sum(x*np.log(np.maximum(np.abs(tail),1e-300)),axis=-1)/np.sum(x*x)
    valid &= slope > 1/(z[-1]-z[0])
    if not np.any(valid):
        return inverter(z,df,*params)
    extra = h*np.arange(1,2*n-1)
    r = np.where(valid,slope,0)[...,None]*extra
    factor = np.exp(-r) if method=="exponential" else (1+r/3)**(-3)
    extended = np.concatenate((df,df[..., -1:]*factor),axis=-1)
    result = inverter(np.r_[z,z[-1]+extra],extended,*params)
    if np.all(valid):
        return tuple(v[..., :n].copy() for v in result)
    plain = inverter(z,df,*params)
    return tuple(np.where(valid[...,None],v[..., :n],b) for v,b in zip(result,plain))


def synthetic():
    f0,A,k = params = (28520.,40e-12,2080.)
    models = {
        "fast": lambda z: (-100*np.exp(-z),-100*np.exp(-z)),
        "mixed": lambda z: (-100*np.exp(-z)-20*np.exp(-z/6),
                            -100*np.exp(-z)-120*np.exp(-z/6)),
        "algebraic": lambda z: (-100/(1+z/4)**2,-400/(1+z/4)),
    }
    c = np.cos((np.arange(256)+.5)*np.pi/256)
    for name,model in models.items():
        for limit in (10,20,30):
            z = np.linspace(0,limit,limit*100+1)
            f,u = model(z)
            df = -f0/(k*A)*1e-12*np.mean(c*model(z[:,None]+A*1e10*(1+c))[0],axis=1)
            for method in METHODS:
                force,energy = invert_tail(z*1e-10,df,*params,method=method)
                mask = z<=5
                yield [name,limit,method,rms((force*1e12-f)[mask]),
                       rms(((energy-u*1e-22)/MEV)[mask])]


def rms(x):
    return np.sqrt(np.mean(x*x))


def experimental():
    from run_experiment import DATA
    with h5py.File(DATA) as file:
        idx = np.linspace(0,199,5).round().astype(int)
        df = file["FrequencyShift"][idx,:,:][:,idx,:].astype(float)
        z = file["z"][:]*1e-10
        a = file.attrs
        params = a["resonance_frequency"], a["oscillation_amplitude"]*1e-12, a["spring_constant"]
    ref = physics.invert(z,df,*params)[1][..., :501]/MEV
    for limit in (10,20,30):
        n = 100*limit+1
        for method in METHODS:
            _,u = invert_tail(z[:n],df[..., :n],*params,method=method)
            diff = u[..., :501]/MEV-ref
            yield [limit,method,rms(diff),rms(diff-diff.mean(axis=(0,1),keepdims=True)),
                   np.mean(u[...,0])/MEV]


if __name__=="__main__":
    out = Path(__file__).resolve().parents[1]/"reports"/"tail"
    out.mkdir(exist_ok=True,parents=True)
    for name,header,rows in [
        ("synthetic","model,end_A,method,F_rmse_pN,U_rmse_meV",synthetic()),
        ("copc","end_A,method,U_change_rms_meV,contrast_change_rms_meV,mean_U0_meV",experimental())]:
        with (out/(name+".csv")).open("w",newline="") as file:
            w = csv.writer(file,lineterminator="\n")
            w.writerow(header.split(","))
            w.writerows(rows)
