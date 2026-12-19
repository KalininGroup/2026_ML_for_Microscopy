"""Explain Sader-Jarvis bias on a single exponential via its continuum limit."""
import csv
import numpy as np
from scipy.special import i1e
from physics import invert
from classic1024 import OUT


def audit():
    f0,A,k = 28520.,40e-12,2080.
    for length_A in (.5,1.,2.):
        length = length_A*1e-10
        x = A/length
        # Integral of exp(-r/L)/sqrt(r) from zero to infinity = sqrt(pi L).
        ratio = 2*i1e(x)/x * (1+np.sqrt(x)/8+np.sqrt(np.pi/2)*x**1.5)
        for step in (.1,.01,.001):
            z = np.linspace(0,60,round(60/step)+1)*1e-10
            f = -1e-10*np.exp(-z/length)
            df = f0*f*i1e(x)/(k*A)
            pred,u = invert(z,df,f0,A,k)
            yield dict(decay_A=length_A, step_A=step, continuum_bias=ratio-1,
                       force_bias=pred[0]/f[0]-1, energy_bias=u[0]/(f[0]*length)-1)


if __name__=="__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(audit())
    with (OUT/"physics_bias.csv").open("w",newline="") as file:
        w = csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
