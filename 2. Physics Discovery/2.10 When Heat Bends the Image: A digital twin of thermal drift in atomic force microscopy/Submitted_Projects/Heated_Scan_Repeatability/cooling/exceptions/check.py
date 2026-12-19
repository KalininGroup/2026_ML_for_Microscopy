"""One deterministic coefficient fixture, no simulation or outcome access.

Run once with the same Python environment as heaters15, python -IB check.py.
Uses two source files by digest. No instrument, RNG, population or case files.
"""
from pathlib import Path
from time import process_time
from hashlib import sha256
import os
import sys
import resource

resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
if os.getpriority(os.PRIO_PROCESS, 0) < 19:
    os.setpriority(os.PRIO_PROCESS, 0, 19)
for item in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[item] = "1"

here = Path(__file__).resolve().parent
src = here.parent
reset = here.parent
for path,key in [
    (src/"physics.py","b66611555451791438435b9296057d39589304064bbcb4d626d7bb6471269b27"),
    (reset/"robust_bound.py","ae6a7d413560017bfc890fbe1e9ec607542414303dff734954ca0cb59c59c1dd")
]:
    assert sha256(path.read_bytes()).hexdigest() == key
sys.path[:0] = [str(reset), str(src)]
import numpy as np
import physics as ph
import robust_bound as rb

n = ph.apparatus()
r,U,b = ph.modes(n)
D,A = rb.six_loads(n)
t0 = 96 + .525/128
m = ph.MOUNT
corners = list(ph.CORNERS.values())
B = U.T @ n.P
norm = np.linalg.norm
np.set_printoptions(precision=12)
print("first sample s",t0,"mount index",m,"C J/K",n.C[m])
assert m == 39 and n.C[m] == 2.075 and m not in corners

# One extra thermal degree at the mount at the instant of the restart tick.
w = U[m]*n.C[m]
z = (w*np.exp(-r*t0))[:,None]*B
v = z.sum(axis=0)
g = norm(v)
print("unit mount response nm/K",v,"norm",g)
print("2.1 nm pulse K, J", 2.1/g, 2.1*n.C[m]/g)
print("1.1 nm pulse K, J", 1.1/g, 1.1*n.C[m]/g)
W = U.T @ D
k = (abs(w)*np.exp(-.95*r*t0)) @ norm(abs(W @ A)+.05*abs(W)@abs(A),axis=1)
print("robust mount envelope nm/K and nm/J",k,k/n.C[m])
assert k >= g > 0

# One analytical unit trapezoid. No search over protocols.
# The convolution of piecewise-linear input is given by its four slope jumps.
rate = 1.05
h = rate*r
knots = np.array([0.,20.,35.,65.])
jumps = np.array([.05,-.05,-1/30,1/30])
def coeff(t):
    assert t >= knots[-1]
    return rate*b*(np.exp(-np.outer(h,t-knots))@jumps)/h**2

# The cold-start displacement response per kelvin of commanded peak.
u = coeff(155.)
z = (u*np.exp(-h*t0))[:,None]*B
g = norm(z.sum(axis=0))
M = norm(np.cumsum(z,axis=0),axis=1).max()
amp = 1.04/M
print("stage first vector nm/K",z.sum(axis=0),"norm",g,"prefix bound",M)
print("peak command K",amp,"in 3 to 15 K",3 <= amp <= 15)
print("low all-later upper nm",.95*amp*M,"high first lower nm",1.05*amp*g)

# Hidden lag-memory changes immediately BEFORE the final 1 Hz update.
alpha = np.exp(-1/ph.LAG)
x = amp*(U[corners] @ u)
prev = amp*(U[corners] @ coeff(154.))
lost = (1-alpha)/alpha * .10*x
observed = (1-alpha)*1.05*x
safe = alpha*lost+(1-alpha)*.95*x
print("terminal unfiltered unit-gain K",x)
print("memory remaining in low case K",lost)
print("observed rise both cases mK",1000*observed)
print("NE upper nm using 54.865", 54.865*observed[-1])
print("NE with extra 3 mK nm",54.865*(observed[-1]+.003))
print("lower bound valid low memory K",.95*(1-alpha)*prev)
assert np.all(x>0) and np.all(lost>0)
assert np.all(lost<.95*(1-alpha)*prev)
assert np.max(abs(safe-observed)) < 1.e-14
assert .95*amp*M < 1 < 1.05*amp*g
print("Checks complete. CPU seconds",round(process_time(),4))
