"""Small deterministic algebra checks, no simulator, training or episode input."""
import os
from pathlib import Path
from time import process_time, perf_counter
from types import SimpleNamespace
import sys

if __name__ != '__main__' or os.getpriority(os.PRIO_PROCESS, 0) < 19:
    raise SystemExit('Run as a low-priority script at nice 19')
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import decay16 as d


start = process_time()
gaps = []


def close(x, y, tol=2.e-10):
    gap = float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
    if not np.isfinite(gap) or gap > tol:
        raise AssertionError((gap, tol))
    gaps.append(gap)


# Four analytic poles including one equal to the sensor pole and one faster.
rho = np.array([.007, .016, 1./3.3, .5])
U = np.array([[1.,1.,1.,1.], [1.,-1.,1.,-1.],
              [1.,1.,-1.,-1.], [1.,-1.,-1.,1.]]) / 2.
load = np.array([[1.,2.,0.], [-2.,1.,.3], [.1,-.2,.3], [1.,1.,1.]])
m = dict(r=rho, U=U, b=np.array([.013, .002, .003, .001]),
         n=SimpleNamespace(P=load), ids=(0,1,2,3))
profile = [[0,0], [4,2], [7,2], [16,0], [19,0]]
u = np.interp(np.arange(20), *np.asarray(profile).T)
age = np.arange(181)
y, p = d._nominal(m, profile, len(age))
a = np.exp(-1./3.3)
for k, scale in enumerate(d.SCALES):
    r = rho * scale
    z = np.zeros_like(r)
    value = 0.
    # Independent sequential recurrence with exact piecewise-linear ramps.
    for left, right in zip(u[:-1], u[1:]):
        gain = (1.-np.exp(-r))/r
        z = np.exp(-r)*z + scale*m['b']*(left*gain + (right-left)*(1.-gain)/r)
        value = a*value + (1.-a)*(U[-1] @ z)
    for j in age:
        if j:
            value = a*value + (1.-a)*(U[-1] @ (z*np.exp(-r*j)))
        close(value, y[k, j])
        apparent = (U @ (z*np.exp(-r*(j+96.+.525/128.)))) @ load
        close(np.linalg.norm(apparent), p[k, j])

base = np.array([.04,-.05,.03,-.02])
record = np.tile(base, (len(age), 1))
record[:, -1] += y[1]
nominal = d.predict(m, profile, record, base)
assert tuple(nominal) == d.SCORES
close(nominal['decay_history'], p[1])
for name in d.SCORES:
    lookback = 30 if name == 'decay30' else 60
    altered = np.full_like(record, np.nan)
    altered[[150, 150-lookback], -1] = record[[150, 150-lookback], -1]
    close(d.predict(m, profile, altered, base)[name][150], nominal[name][150])
    close(d.predict(m, profile, record[:101], base)[name], nominal[name][:101])
    close(d.predict(m, profile, record[:, -1]+.007, base[-1]+.007)[name], nominal[name])

rate = rho[0]*1.03
reading = .3*np.exp(-age*rate)
pure = d.predict(m, profile, reading, 0.)
gain = (np.linalg.norm(U[:,0] @ load)/abs(U[-1,0])
        * np.exp(-rate*(96.+.525/128.)) * (1.-a*np.exp(rate))/(1.-a))
for key in ('decay30', 'decay60'):
    close(pure[key][1:], reading[1:]*gain)
for value in d.predict(m, [[0.,0.]], np.zeros(7), 0.).values():
    close(value, 0.)
before = perf_counter()
long = d.predict(m, profile, .3*np.exp(-np.arange(1801)*rate), 0.)
elapsed = perf_counter()-before
assert all(v.shape == (1801,) and np.isfinite(v).all() for v in long.values())
print('PASS', len(gaps), 'closed-form checks including lag history and prefix causality')
print('Maximum absolute gap', max(gaps), 'four-pole 1801-tick call ms', elapsed*1000)
print('After-import fixture CPU s', process_time()-start, 'total before exit', process_time())
