import os
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from model import *
from evaluate import matches,detect,tune
from train import target
device='cpu'
torch.set_num_threads(2)
assert not (set(TRAIN)&set(VAL) or set(TRAIN)&set(TEST) or set(VAL)&set(TEST))
assert min(VAL)-max(TRAIN)==min(TEST)-max(VAL)==6
for seed in range(4):
    masks=[fixed_mask(91,r,seed) for r in RATES]
    assert [int(m.sum()) for m in masks]==[104858,262144,524288]
    assert np.all(masks[0]<=masks[1]) and np.all(masks[1]<=masks[2])
    assert np.array_equal(masks[1],fixed_mask(91,25,seed))
print('disjoint blocks, counts and nested masks PASS')
x=torch.rand(3,1,128,128)
m=(torch.rand_like(x)<.25).float()
x2=x.masked_fill(m==0,float('nan'))
z=observed(x,m)
assert torch.equal(z,observed(x2,m)) and torch.count_nonzero(z[m==0])==0
for j in range(len(x)):
    vals=x[j][m[j].bool()]
    assert torch.allclose(z[j][m[j].bool()],(vals-vals.mean())/torch.sqrt(vals.var(unbiased=False)+1e-5),atol=2e-6)
assert torch.equal(inputs(z,m,True)[:,1],m[:,0])
r=reconstruct(x,m)
assert torch.equal(z[m.bool()],r[m.bool()])
assert torch.equal(r,reconstruct(x2,m))
assert torch.equal(inputs(r,m,True)[:,0],inputs(r,m,False)[:,0])
assert inputs(r,m,False)[:,1].std(dim=(1,2)).max()==0
assert torch.equal(inputs(r,m,True)[:,1],m[:,0])
net=UNet().eval()
for method in ('recon','classical','aware','direct'):
    a=detect(x[0,0].numpy(),m[0,0].numpy(),method,net if method!='classical' else None,device)
    b=detect(x2[0,0].numpy(),m[0,0].numpy(),method,net if method!='classical' else None,device)
    assert np.array_equal(a,b)
print('unsampled NaN intervention all detectors PASS')
p=np.array([[0,0,1],[9,0,1],[18,0,1],[27,0,1]])
truth=np.array([[4,0],[13.001,0],[18.1,0],[18.5,0]])
assert list(matches(p,truth)[0])==[True,False,True,False]
assert matches(p[:0],truth)[0].size==0
assert tune(np.array([1.,1.,.1]),np.array([True,False,False]),1)==(2/3,1.)
assert target(np.array([[120.5,21.5],[1023.5,1023.5]]))[21,120]==1.
print('inclusive 4 px boundary, nearest unique, ties, empty predictions and XY PASS')
