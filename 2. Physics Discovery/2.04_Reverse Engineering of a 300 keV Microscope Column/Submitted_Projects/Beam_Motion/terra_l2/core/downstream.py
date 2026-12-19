"""Post-acquisition solver diagnostic. Inspect no references. Retain the primary estimator unchanged."""
from pathlib import Path
import numpy as np
import sys,time,shutil
from datetime import datetime,timezone
from .inversion import Fit,lower
from .upper import COLS
from .extract import extract
from .pipeline import digest,solve,validate
from .protocol import ROOT,read,save
from .cut import cut
from .update import refresh

def safeguard(camera,source,folder):
    first=read(source/'lower.json')
    initial=np.load(source/'lower.npz')
    n=validate(camera)
    triggered=first['cost']>2*first['n'] or 'maximum' in first['status']
    status=dict(initial=first,triggered=triggered,selected=False,stages=[])
    if triggered:
        data=lower(extract(camera))
        x=initial['t'].copy()
        # At high excitation the beam can pass through a very narrow focus.
        # First condition the objective on broad low-excitation images and Au.
        # Restore all settings before comparing costs and after freeing every parameter.
        for limit in [.51,2.]:
            rows=[q for q in data if 0<q['lens'][4]<=limit]
            step=Fit(rows,4,'linear')
            step.cols=np.arange(16,20);step.np=len(step.cols)
            x=step.solve(x,max_nfev=38)
            status['stages'].append(dict(excitation_limit=limit,active=4,cost=float(step.res.cost),
                 nfev=int(step.res.nfev),message=str(step.res.message),objective=x[16:20].tolist()))
            print('Objective restart',status['stages'][-1],flush=True)
        joint=Fit(data,4,'soft_l1')
        x=joint.solve(x,max_nfev=54)
        stage=dict(excitation_limit=2.,active=len(joint.cols),cost=float(joint.res.cost),
                   nfev=int(joint.res.nfev),message=str(joint.res.message),objective=x[16:20].tolist(),
                   max_abs_residual=float(np.max(abs(joint.residual))))
        status['stages'].append(stage)
        print('Full recovery',stage,flush=True)
        status['selected']=stage['cost']<first['cost']
        if status['selected']:
            np.savez(folder/'recovered.npz',t=x,C=joint.post)
            solve(camera,folder,modes=['ratio'],cached=folder/'recovered.npz',detail=True)
            refresh(camera,folder,folder)
            cut(folder,folder,n)
    if not status['selected']:
        shutil.copy2(source/'cut.json',folder/'cut.json')
    save(folder/'diagnostic.json',status)
    shutil.copy2(folder/'cut.json',folder/'guarded.json')
    return status
