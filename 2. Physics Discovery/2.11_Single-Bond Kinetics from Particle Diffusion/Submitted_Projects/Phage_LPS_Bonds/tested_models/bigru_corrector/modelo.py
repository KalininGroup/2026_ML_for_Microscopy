import torch
from torch import nn

class Corrector(nn.Module):
    def __init__(self,n_features,variant='A3',hidden=64,layers=2,dropout=.1):
        super().__init__();self.variant=variant
        self.gru=nn.GRU(n_features,hidden,num_layers=layers,dropout=dropout if layers>1 else 0,batch_first=True,bidirectional=True)
        self.head=nn.Linear(2*hidden,6)
        if variant=='A3':
            nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,x,base):
        z,_=self.gru(x.transpose(1,2));delta=self.head(z).transpose(1,2)
        return base+delta if self.variant=='A3' else delta

def loss_fn(logits,target,base,variant,kl_weight=.01):
    valid=target.ne(-100)
    if not bool(valid.any()):raise ValueError('Ventana sin objetivos sintéticos')
    ce=nn.functional.cross_entropy(logits,target,ignore_index=-100)
    if variant!='A3':return ce
    logq=base.float().log_softmax(1);q=logq.exp()
    kl=(q*(logq-logits.float().log_softmax(1))).sum(1)[valid].mean()
    return ce+kl_weight*kl
