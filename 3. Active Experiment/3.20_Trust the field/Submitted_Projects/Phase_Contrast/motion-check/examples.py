"""Analytical histories for software tests. No stochastic draws, labels or trial records."""
import numpy as np

CASES=('steady','step','two_regions','pulse')


def example(name):
    """Raw object/reference image pairs, shape (16,2,128,128), without noise."""
    if name not in CASES:
        raise ValueError('Unknown illustration.')
    y,x=np.indices((128,128),dtype=float)/128
    a,b=2*np.pi*x,2*np.pi*y
    phase=.31*np.sin(a+.31)+.10*np.cos(a-b)+.06*np.sin(3*b-a)
    reference=.08*np.sin(a+b)+.04*np.cos(2*a-b)
    low=.40*np.exp(-.5*(((x-.35)/.09)**2+((y-.56)/.08)**2))
    high=-.27*np.exp(-.5*(((x-.67)/.068)**2+((y-.34)/.08)**2))
    profiles={
        'steady':((0,0,0,0,0),(0,0,0,0,0)),
        'step':((0,1,1,1,1),(0,0,0,0,0)),
        'two_regions':((0,.28,.43,.70,1),(0,0,.37,.72,1)),
        'pulse':((0,0,0,0,0),(0,.5,1,-.86,0)),
    }
    left,right=profiles[name]
    obj=np.repeat(np.array(left)[:,None,None]*low+np.array(right)[:,None,None]*high,
                  [1,1,2,4,8],axis=0)
    carrier=28*a+reference
    mean,visibility={'steady':(30.,.35),'step':(66.,.33),
                     'two_regions':(98.,.39),'pulse':(41.,.28)}[name]
    raw=np.empty((16,2,128,128),dtype='<u2')
    raw[:,0]=np.rint(mean*(1+visibility*np.cos(carrier+phase+obj)))
    raw[:,1]=np.rint(mean*(1+visibility*np.cos(carrier)))
    return raw
