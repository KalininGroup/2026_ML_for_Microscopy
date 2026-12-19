"""Online shared-height FM-AFM refinement and a fixed-cost equilibrium benchmark."""
import csv
import operator
import h5py
import numpy as np
from scipy.sparse import kron
from acquisition import acquire
from full_reference import fingerprint
from run_experiment import DATA, ROOT, MEV
from score1024 import profiles, basis, score


def choose_height(z, shifts):
    """Bisect the interval with the largest estimated quadratic interpolation error."""
    z = np.asarray(z, dtype=float)
    values = np.asarray(shifts, dtype=float)
    if (z.ndim != 1 or z.size < 3 or values.shape[0] != z.size or
            not np.all(np.isfinite(values)) or not np.all(np.isfinite(z))):
        raise ValueError("Need at least three measured planes and finite shifts")
    order = np.argsort(z)
    x = z[order]
    widths = np.diff(x)
    if np.any(widths <= 0):
        raise ValueError("Duplicate plane")
    slopes = np.diff(values[order].reshape(len(x), -1), axis=0) / widths[:, None]
    d2 = 2*np.diff(slopes, axis=0)/(widths[1:]+widths[:-1])[:,None]
    curvature = np.sqrt(np.mean(d2**2, axis=1))
    local = np.pad(curvature,1,mode="edge")
    priority = widths**2*(local[:-1]+local[1:])/2
    i = np.argmax(priority) if priority.max() else np.argmax(widths)
    return (x[i]+x[i+1])/2


def scan(measure, bounds, count, policy):
    """Callback returns a single flat vector of measured frequency shifts (Hz)."""
    count = operator.index(count)
    if count < 5 or policy not in ("adaptive","uniform","quadratic"):
        raise ValueError("Expected valid policy and at least five heights")
    lo,hi = bounds
    if not hi > lo:
        raise ValueError("Invalid bounds")
    t = np.linspace(0,1,5 if policy=="adaptive" else count)
    z = (lo+(hi-lo)*t**(1 if policy=="uniform" else 2))[::-1].tolist()
    values = [measure(h) for h in z]
    while len(z)<count:
        h = choose_height(z,values)
        values.append(measure(h))
        z.append(h)
    return np.asarray(z),np.asarray(values)


def main():
    key = fingerprint([DATA,ROOT/"src/physics.py",ROOT/"src/full_reference.py"])
    cache = ROOT/".cache"/key
    if not (cache/"energy_J.npy").exists():
        raise FileNotFoundError("Build the read-only reference first using full_reference.py")
    with h5py.File(DATA) as f:
        native = tuple(f[k][:].astype(float) for k in "yxz")
        a = f.attrs
        params = (float(a["resonance_frequency"]),float(a["oscillation_amplitude"])*1e-12,
                  float(a["spring_constant"]))
    y,x = [np.linspace(a[0],a[-1],8) for a in native[:2]]
    xy = kron(basis(y,native[0]),basis(x,native[1]),format="csr")
    truth = [np.load(cache/(k+".npy"),mmap_mode="r").reshape(-1,len(native[2]))
             for k in ("FrequencyShift","force_N","energy_J")]
    mask = np.ones(truth[0].shape[0],dtype=bool)
    out = ROOT/"reports"/"sampling"
    out.mkdir(exist_ok=True,parents=True)
    with (out/"rmse.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["policy","samples","nominal_s","df_Hz","near_df_Hz","force_pN","energy_meV","ordered_z_A"])
        for count in [16,8,32]:
            for policy in ("adaptive","quadratic","uniform"):
                history = []
                def measure(h):
                    rows = acquire(DATA,(y,x,[h]),.05,"equilibrium",signal_cache=cache)
                    history.append(rows)
                    return rows[:,3]
                z,_ = scan(measure,native[2][[0,-1]],count,policy)
                data = np.vstack(history)
                pred = profiles(data,(y,x,np.sort(z)),native,"pchip",params)
                vals = [score(t,xy,p,mask,int((native[2]<=5).sum()) if i==0 else None)
                        for i,(t,p) in enumerate(zip(truth,pred))]
                row = [policy,len(data),len(data)*.05,vals[0][0],vals[0][2],vals[1][0]*1e12,vals[2][0]/MEV]
                writer.writerow(row+[" ".join(map(str,z.tolist()))])
                f.flush()
                print(row,flush=True)


if __name__=="__main__":
    main()
