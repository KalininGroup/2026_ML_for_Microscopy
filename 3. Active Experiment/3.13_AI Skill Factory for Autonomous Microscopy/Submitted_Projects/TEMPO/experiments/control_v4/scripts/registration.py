"""Offline comparison on cached, pre-smoothed development pairs. No live score."""
from pathlib import Path
import json,time
import numpy as np
from scipy.ndimage import gaussian_filter,sobel
from scipy.fft import fft2,ifft2,fftshift
def estimate(a,b,mode):
    factor=2 if mode=='coarse' else 1
    def transform(im):
        im=im[::factor,::factor].astype('f')
        if mode=='gradient':z=sobel(im,axis=1)
        else:z=im-gaussian_filter(im,4)
        if mode!='untapered':z*=np.outer(np.hanning(len(z)),np.hanning(len(z)))
        return fft2(z)
    c=transform(b)*transform(a).conj()
    if mode!='unweighted':c/=np.maximum(abs(c),abs(c).max()*1e-4+1e-20)
    z=fftshift(ifft2(c).real)
    p=np.unravel_index(z.argmax(),z.shape)
    coord=np.array(p,float)-len(z)//2
    peak=float(z[p])
    if mode!='integer':
        for k in range(2):
            l,h=[float(np.roll(z,i,k)[p]) for i in (1,-1)]
            coord[k]+=.5*(h-l)/max(2*peak-l-h,1e-20)
    return coord*factor,float((peak-z.mean())/z.std())
def main():
    results=[]
    for name in ('diag_order','iso_first','iso_again','study_height','study_more'):
        obj=json.loads(Path('experiments/raw/'+name+'.json').read_text())
        for i,e in enumerate(obj['events'],1):
            if e['task']!='eucentric_height':continue
            r=next(x for x in obj['official']['tasks'][e['task']]['runs'] if x['seed']==e['seed'])
            p=e['pairs'][0]
            z=np.load(f'../control-cache/{name}-{i}-1.npz')
            a,b=z['a'],z['b']
            for mode in ['phase','unweighted','gradient','coarse','untapered','integer']:
                t=time.perf_counter()
                d,q=estimate(a,b,mode)
                dt=time.perf_counter()-t
                rev,_=estimate(b,a,mode)
                est=float(d@[-np.cos(np.deg2rad(83.77)),np.sin(np.deg2rad(83.77))])*p['px_nm']/p['sine_span']/1000
                results.append(dict(session=name,seed=e['seed'],mode=mode,estimate_um=est,absolute_error_um=abs(r['start_um']+est),
                    q=q,passes_peak_gate=q>=12,reverse_error_px=np.linalg.norm(d+rev),seconds=dt,cv=float(a.std()/a.mean())))
    Path('results/registration.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
