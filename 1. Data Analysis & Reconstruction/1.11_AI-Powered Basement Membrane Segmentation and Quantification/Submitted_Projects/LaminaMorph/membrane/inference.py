import torch
from torch import nn
class TEMNet(nn.Module):
    """PlainConvUNet 2D E1, solo salida a máxima resolución."""
    def __init__(self,widths):
        super().__init__()
        def block(a,b,s):
            return nn.Sequential(nn.Conv2d(a,b,3,s,1),nn.InstanceNorm2d(b,affine=True),nn.LeakyReLU(.01),
                                 nn.Conv2d(b,b,3,1,1),nn.InstanceNorm2d(b,affine=True),nn.LeakyReLU(.01))
        self.enc=nn.ModuleList(block(widths[i-1] if i else 1,b,2 if i else 1) for i,b in enumerate(widths))
        self.up=nn.ModuleList(nn.ConvTranspose2d(widths[i],widths[i-1],2,2) for i in reversed(range(1,len(widths))))
        self.dec=nn.ModuleList(block(2*b,b,1) for b in reversed(widths[:-1]))
        self.head=nn.Conv2d(widths[0],2,1)
    def forward(self,x):
        skips=[]
        for layer in self.enc:
            x=layer(x)
            skips.append(x)
        for up,dec,skip in zip(self.up,self.dec,skips[-2::-1]):
            x=dec(torch.cat([up(x),skip],dim=1))
        return self.head(x)
import numpy as np
from pathlib import Path
import json

def load_model(directory,method='S3',device='cpu'):
    d=Path(directory)
    cfg=json.loads((d/'config.json').read_text())
    model=TEMNet(cfg['widths'])
    model.load_state_dict(torch.load(d/'tem.pt',map_location='cpu',weights_only=True))
    if method=='S3':
        delta=torch.load(d/'S3_decoder.pt',map_location='cpu',weights_only=True)
        model.requires_grad_(False)
        for layer in [*model.up[-3:],*model.dec[-3:],model.head]:layer.requires_grad_(True)
        if set(delta)!={k for k,v in model.named_parameters() if v.requires_grad}:raise ValueError('Decoder incompatible')
        model.load_state_dict(delta,strict=False)
    elif method!='S1':raise ValueError('Use S1 or S3')
    return model.eval().to(device)

def segment(model,image):
    if image.ndim!=2 or image.dtype!=np.uint8 or min(image.shape)<512:raise ValueError('Expected grayscale uint8 >=512x512')
    x=image.astype('float32')
    x=(x-x.mean())/max(x.std(),1e-6)
    return (predict(model,x)>.5).astype('uint8')

@torch.inference_mode()
def predict(model,x):
    P=512
    device=next(model.parameters()).device
    model.eval()
    h,w=x.shape
    def starts(n):return list(range(0,n-P,P//2))+[n-P]
    win=np.maximum(np.outer(np.hanning(P),np.hanning(P)),.03).astype('float32')
    accum=np.zeros_like(x);den=np.zeros_like(x)
    for i in starts(h):
        for j in starts(w):
            sl=np.s_[i:i+P,j:j+P]
            a=torch.from_numpy(x[sl].copy())[None,None].to(device)
            prob=model(a).softmax(1)[0,1].cpu().numpy()
            accum[sl]+=win*prob;den[sl]+=win
    if not np.isfinite(accum).all() or den.min()<=0:raise ValueError('Predicción no válida')
    return accum/den

