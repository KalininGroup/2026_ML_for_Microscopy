"""Adapter for a sparse WSe2 host canvas with a known boolean sampling mask."""
from pathlib import Path
import hashlib,json
import numpy as np
from evaluate import detect,load
from model import RATES
ROOT=Path(__file__).resolve().parent

class Detector:
    def __init__(self,method='direct',device='cpu'):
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
