"""Falsification checks for leakage across compositions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import numpy as np
from predict import grouped,quantile
rng=np.random.default_rng(16)
g=np.repeat(np.arange(5),32)
x=rng.normal(size=(len(g),3))
y=abs(rng.normal(size=len(g)))
p,f=grouped(x,y,g)
y[g==1]+=100
u,k=grouped(x,y,g)
assert np.array_equal(p[g==1],u[g==1]) and k['1']==f['1']
assert np.any(p[g==2]!=u[g==2])
assert quantile(np.array([1.,2.,3.,5.,6.]),np.array([0,0,0,1,2]),.5)==5
print('Changing every held-out label left its own errors and radii unchanged.')
