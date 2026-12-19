from train import *
from twinlitho import geometry,metrics
from time import perf_counter
def predict(net,t,scale):
    x=torch.tensor(t[None,None],dtype=torch.float32)
    return (dose(net,x)*scale).clamp(0,4)[0,0].numpy().astype(float)

