"""SI units. Last dimension is ascending closest-approach distance."""
import numpy as np
from scipy.signal import fftconvolve


def _grid(z_m, f0_hz, amplitude_m, k_n_m):
    z = np.asarray(z_m, dtype=float)
    params = np.asarray([f0_hz, amplitude_m, k_n_m])
    if not np.all(np.isfinite(params) & (params > 0)):
        raise ValueError("positive finite f0, amplitude and stiffness required")
    if z.ndim != 1 or z.size < 2 or not np.isfinite(z).all():
        raise ValueError("expected a finite 1D z axis")
    h = (z[-1]-z[0]) / (len(z)-1)
    if h <= 0 or not np.allclose(np.diff(z), h, rtol=5e-4, atol=0):
        raise ValueError("z must be increasing and uniformly spaced")
    return len(z), h


def _weights(n, h, f0, A, k):
    # Sader & Jarvis (2004), Eq. 9. Integrate the singular kernel
    # exactly on each interval for piecewise linear frequency shifts.
    p, q = np.sqrt(np.arange(n-1)), np.sqrt(np.arange(1,n))
    integral = 2*np.sqrt(h)/(p+q)
    fraction = (q+2*p)/(3*(p+q))
    c = np.sqrt(A)/(8*np.sqrt(np.pi))
    d = A**1.5/np.sqrt(2)/h
    left = (h/2 + integral*(c*(1-fraction)+d))*(2*k/f0)
    right = (h/2 + integral*(c*fraction-d))*(2*k/f0)
    # Reverse convolution includes all but the final input column.
    a = np.r_[left, 0.] + np.r_[0., right]
    b = np.r_[0., right]
    # Trapezoidal integration of force, including its endpoint correction.
    return (a,b), tuple(h*(np.cumsum(w)-w/2) for w in (a,b))


def _apply(data, weights, variance=False):
    a, b = weights
    n = len(a)
    values = np.asarray(data, dtype=float)
    if values.ndim < 1 or values.shape[-1] != n or not np.isfinite(values).all():
        raise ValueError("finite data with z on last axis required")
    if variance:
        a, b = a*a, b*b
    # Bound FFT workspace even for whole volumes.
    out = np.empty(values.shape)
    src, dst = values.reshape(-1,n), out.reshape(-1,n)
    step = max(1, 250000//n)
    for i in range(0,len(src),step):
        chunk = src[i:i+step]
        v = fftconvolve(chunk[:, -2::-1], a[None,:], axes=-1)
        dst[i:i+step, :-1] = v[:,n-2::-1] + chunk[:, -1:]*b[:0:-1]
        dst[i:i+step, -1] = 0.
    return out


def invert(z_m, df_hz, f0_hz, amplitude_m, k_n_m):
    """Return force [N] and energy [J], both zero at the last z."""
    grid = _grid(z_m, f0_hz, amplitude_m, k_n_m)
    return tuple(_apply(df_hz, w) for w in _weights(*grid, f0_hz, amplitude_m, k_n_m))


def uncertainty(z_m, sigma_hz, f0_hz, amplitude_m, k_n_m):
    """Propagate independent frequency errors, return force and energy SD."""
    grid = _grid(z_m, f0_hz, amplitude_m, k_n_m)
    sd = np.asarray(sigma_hz, dtype=float)
    if sd.ndim == 0:
        sd = np.full(grid[0], sd)
    if np.any(sd < 0):
        raise ValueError("SD cannot be negative")
    return tuple(np.sqrt(np.maximum(_apply(sd*sd, w, True), 0.))
                 for w in _weights(*grid, f0_hz, amplitude_m, k_n_m))


def forward(z_m, force_n, f0_hz, amplitude_m, k_n_m):
    """Finite amplitude first harmonic, linear interpolation and zero far tail."""
    n,h = _grid(z_m, f0_hz, amplitude_m, k_n_m)
    force = np.asarray(force_n, dtype=float)
    if force.shape[-1] != n:
        raise ValueError("wrong z length")
    count = max(128, int(8*amplitude_m/h))
    cos = np.cos(np.pi*(np.arange(count)+.5)/count)
    r = (1+cos)*amplitude_m/h
    i = np.floor(r).astype(int)
    w = -f0_hz*cos/(count*amplitude_m*k_n_m)
    kernel = np.bincount(np.r_[i,i+1], np.r_[w*(1-(r-i)),w*(r-i)], minlength=n)[:n]
    # Pad to use the same zero-terminal convolution.
    return _apply(np.concatenate([force, np.zeros_like(force[..., :1])], axis=-1),
                  (np.r_[kernel,0.], np.zeros(n+1)))[..., :-1]


def separate(u):
    """Common background estimated as median of four corner patches."""
    u = np.asarray(u)
    if u.ndim != 3:
        raise ValueError("expected y,x,z")
    ny,nx = [max(1,round(n*.075)) for n in u.shape[:2]]
    corners = np.concatenate([u[:ny],u[-ny:]])
    ref = np.concatenate([corners[:,:nx],corners[:,-nx:]],axis=1)
    bulk = np.broadcast_to(np.median(ref,axis=(0,1)), u.shape)
    return u-bulk, bulk


def validate():
    """Independent exponential benchmark using scaled modified Bessel I1."""
    from scipy.special import i1e
    z = np.linspace(0,3e-9,3001)
    f0, A, k = args = 28520., 40e-12, 2080.
    length = 1e-10
    force = -1e-10*np.exp(-z/length)
    df = f0*force*i1e(A/length)/(k*A)
    f, e = invert(z,df,*args)
    def rel(y,truth):
        return float(np.linalg.norm(y-truth)/np.linalg.norm(truth))
    return {"force_relative_l2":rel(f,force),
            "energy_relative_l2":rel(e,force*length),
            "forward_relative_l2":rel(forward(z,force,*args),df)}
