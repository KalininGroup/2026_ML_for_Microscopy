"""Deterministic illustrations, with no sampled noise or scientific assessment."""
import numpy as np
import examples

CASES=(*examples.CASES,'phase_drift','drift_pulse')


def drift(idx,pulse=False):
    """Algebraic test of separated object/reference piston offsets, without image translation."""
    y,x=np.indices((128,128))*2*np.pi/128
    obj=.17*np.cos(x-.4)+.08*np.cos(2*y-x+.15)
    blob=.38*np.exp(-.5*(((x-3.7)/.35)**2+((y-2.5)/.48)**2))
    bg=.035*np.sin(2*x+y)
    result=np.empty((16,2,128,128),dtype=np.uint16)
    for i in range(16):
        offset=.56*np.sin(.38*i+idx/7)
        effect=(0.,.6,1.,1.,-.5,-.5,-.5,-.5,*([0.]*8))[i] if pulse else min(1.,i/3)
        level=62+idx
        result[i,0]=np.rint(level*(1+.33*np.cos(28*x+bg+obj+effect*blob+offset)))
        result[i,1]=np.rint(level*(1+.33*np.cos(28*x+bg-.7*offset)))
    return result


def get(case):
    if case in examples.CASES:
        return examples.example(case)
    if case not in CASES:
        raise ValueError('Unknown demonstration')
    return drift(0,pulse=case=='drift_pulse')
