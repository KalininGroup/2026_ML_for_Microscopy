"""Finite amplitude first-harmonic inversion on a uniform closest-approach grid."""
from pathlib import Path
import csv
import numpy as np
from scipy.signal import lfilter
from scipy.special import i1e
from scipy.integrate import cumulative_trapezoid
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu
import physics


def kernel(h, amplitude_m, n):
    """Integral of the semicircle weight on each linear segment of F."""
    m = min(n-1, int(np.ceil(2*amplitude_m/h)))
    t = np.clip(np.arange(m+1)*h/amplitude_m - 1, -1, 1)
    return np.diff(np.arcsin(t) + t*np.sqrt(1-t*t))/np.pi


def invert(z_m, df_hz, f0_hz, amplitude_m, k_n_m, *, ridge=0.):
    """Return force N, potential J, zero beyond last node. Last df is omitted.

    ridge penalizes the squared norm of the segment forces' differences
    in the normalized linear system. No automatic baseline subtraction.
    """
    n,h = physics._grid(z_m,f0_hz,amplitude_m,k_n_m)
    df = np.asarray(df_hz,dtype=float)
    if df.ndim < 1 or df.shape[-1] != n or not np.isfinite(df).all():
        raise ValueError("finite df with last dimension len(z) required")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("invalid ridge")
    w = kernel(h,amplitude_m,n)
    # Starting from the far end turns the upper triangular matrix into
    # a causal convolution on differences F[i]-F[i+1].
    b = df[..., -2::-1]*(2*k_n_m*h/f0_hz)
    if ridge:
        mat = diags(w.tolist(), -np.arange(len(w)), shape=(n-1,n-1), format="csc")
        solver = splu((mat.T@mat + ridge*eye(n-1)).tocsc())
        diff = solver.solve(mat.T@b.reshape(-1,n-1).T).T.reshape(b.shape)
    else:
        diff = lfilter([1.],w,b,axis=-1)
    force = np.concatenate([np.zeros_like(b[..., :1]),np.cumsum(diff,axis=-1)],axis=-1)
    u = cumulative_trapezoid(force,dx=h,axis=-1,initial=0.)
    return force[...,::-1],u[...,::-1]


def benchmark():
    params = (28520.,40e-12,2080.)
    f0,A,k = params
    rng = np.random.default_rng(42)
    for model, terms in [
        ("exponential",[(-100.,1.)]),
        ("Morse",[(200.,.5),(-200.,1.)]),
        ("long_tail",[(-100.,1.),(-20.,6.)])
    ]:
        for end in (5,30):
            z = np.linspace(0,end,100*end+1)*1e-10
            f,u,df = np.zeros((3,len(z)))
            for strength, length in terms:
                L = length*1e-10
                component = strength*1e-12*np.exp(-z/L)
                f += component
                u += component*L
                df += component*i1e(A/L)*f0/(k*A)
            for sigma in (0.,.04):
                obs = df + sigma*rng.standard_normal((32 if sigma else 1,len(z)))
                for label, fn, opts in [("SJ",physics.invert,{}),("matrix",invert,{}),
                                        ("ridge",invert,dict(ridge=.001))]:
                    pred = fn(z,obs,*params,**opts)
                    row = dict(model=model,end_A=end,sigma_Hz=sigma,method=label,runs=len(obs))
                    for key,value,true in zip(("F","U"),pred,(f,u)):
                        rel = np.linalg.norm(value-true,axis=1)/np.linalg.norm(true)
                        row[key+"_mean_rel_L2"] = rel.mean()
                        row[key+"_sd_rel_L2"] = rel.std()
                    yield row


if __name__=="__main__":
    folder = Path(__file__).resolve().parents[1]/"reports"/"inverse"
    folder.mkdir(exist_ok=True,parents=True)
    rows = list(benchmark())
    with (folder/"synthetic.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
