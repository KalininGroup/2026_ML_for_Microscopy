"""Description-only generator. Run from this bundle or add its directory to sys.path."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import json,functools,numpy as np
from scipy.ndimage import uniform_filter,maximum_filter
from fixed import filt,params
from source.historical_prior import correction

@functools.lru_cache(maxsize=4)
def profiles(file):
    return json.loads((ROOT/file).read_text())

def film(d,profile):
    m=d['meso_image']; mask=d['maps']['cls']==1
    if not mask.any():return m.copy()
    p=[v for v in profiles(profile) if v['sample']==d['sample']]
    if not p:return filt(m,mask,params(d)[0])
    weights=np.exp(-.5*((np.array([v['df'] for v in p])-d['optics']['defocus_nm'])/5)**2)
    gains=np.exp(np.average([v['g'] for v in p],axis=0,weights=weights))
    gains[:2]=1.
    return filt(m,mask,gains)

@functools.lru_cache(maxsize=4)
def network(file,device):
    import torch
    from model import Residual
    n=Residual().to(device=device,memory_format=torch.channels_last)
    n.load_state_dict(torch.load(ROOT/file,map_location=device,weights_only=True))
    return n.eval()

def prediction(d,weight,scale,profile='film.json'):
    y=film(d,profile)
    if weight=='film':return y
    if weight=='prior':
        delta=correction(d)
        return y if delta is None else y-delta
    c=d['maps']['cls']; valid=np.isin(c,[2,4,5,6,7])
    if not valid.any():return y
    import torch
    from model import SAMPLES
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x=np.stack((d['meso_image'],d['maps']['thickness_nm'],c,np.full(c.shape,d['optics']['defocus_nm'],'f'))).astype('f',copy=False)
    with torch.inference_mode():
        inp=torch.from_numpy(x)[None].to(device=device,memory_format=torch.channels_last)
        r=network(weight,device)(inp,torch.tensor([SAMPLES.index(d['sample'])],device=device))[0,0].cpu().numpy()
    gate=uniform_filter(maximum_filter(valid,size=7).astype('f'),size=9)
    return y+np.float32(scale)*gate*r

def generate(description):
    config=json.loads((ROOT/'selection.json').read_text())
    arm=config['per_sample'].get(description['sample'],config['default'])
    if arm=='meso':return np.array(description['meso_image'])
    if arm=='fixed':
        from fixed import generate as baseline
        return baseline(description)
    weight,scale=config['arms'][arm]
    return prediction(description,weight,scale)

def enhance(image,meta):
    from mlm3.hrtem import baseline
    return baseline(image,meta)
