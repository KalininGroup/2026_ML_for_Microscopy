"""Adapter for a sparse WSe2 host canvas with a known boolean sampling mask."""
from pathlib import Path
import hashlib,json
import numpy as np
from evaluate import detect,load
from model import device_setup,RATES
ROOT=Path(__file__).resolve().parent

class Detector:
    def __init__(self,method='aware',device='cpu'):
        lock=json.loads((ROOT/'lock.json').read_text())[method]
        self.thresholds=lock['thresholds']
        self.device=device
        self.method=method
        if lock['step']:
            path=ROOT/f"{method}-{lock['step']}.pt"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==lock['sha']
        self.net=load(method,lock['step'],device)

    def __call__(self,canvas,mask,rate):
        """Return rows [x, y, score]. Pixel [0,0] has center (0.5, 0.5)."""
        if canvas.shape!=(1024,1024) or mask.shape!=canvas.shape or mask.dtype!=np.bool_:
            raise ValueError('Expected 1024x1024 grayscale canvas and boolean mask')
        if rate not in RATES or int(mask.sum())!=round(rate*mask.size/100):
            raise ValueError('Use a calibrated mask budget of 10, 25 or 50 percent')
        if not np.isfinite(canvas[mask]).all():
            raise ValueError('Observed intensities must be finite')
        return detect(np.where(mask,canvas,0),mask,self.method,self.net,self.device,self.thresholds[str(rate)])

if __name__=='__main__':
    from model import frame,fixed_mask
    device=device_setup()
    x=frame(88)
    m=fixed_mask(88,25,1)
    y=Detector(device=device)(np.where(m,x,np.nan),m,25)
    print('predictions',len(y),'device',device)
    if (ROOT/'predictions.npz').exists():
        expected=np.load(ROOT/'predictions.npz')['aware_88_1_25']
        from scipy.spatial.distance import cdist
        from scipy.optimize import linear_sum_assignment
        d=cdist(y[:,:2],expected[:,:2])
        a,b=linear_sum_assignment(d)
        print('vs saved GPU coordinates',len(expected),'exact',int((d[a,b]==0).sum()),
              'within 4 px',int((d[a,b]<=4).sum()),'max displacement',d[a,b].max())
        if device=='cuda':
            assert np.array_equal(y[:,:2],expected[:,:2])
            print('frozen GPU coordinate replay PASS')
