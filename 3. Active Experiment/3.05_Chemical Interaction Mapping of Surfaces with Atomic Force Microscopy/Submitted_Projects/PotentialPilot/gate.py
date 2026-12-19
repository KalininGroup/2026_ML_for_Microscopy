"""Run from repo root with the verified TipVoxel file."""
from pathlib import Path
import hashlib
import os
import time
import datetime
import h5py
import numpy as np
from physics import forward, invert

source = Path('_tmp/verified/CoPc_Current_FrequencyShift_clean.h5')
out = Path('runs')
out.mkdir(exist_ok=True)
with source.open('rb') as stream:
    if hashlib.file_digest(stream, 'sha256').hexdigest() != '441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398':
        raise ValueError('Check TipVoxel SHA256')

start = time.perf_counter()
print(os.getpid(), datetime.datetime.now().isoformat(), flush=True)
with h5py.File(source) as h, h5py.File(out/'gate.h5', 'w') as result:
    a = h.attrs
    args = a['z_spacing'], a['oscillation_amplitude']/100, a['spring_constant'], a['resonance_frequency']
    z = h['z'][:]
    df = h['FrequencyShift']
    current = h['Current'][:,:,0]
    y,x = np.indices(current.shape)
    corners = [(abs(x-i)<=7)&(abs(y-j)<=7) for i in (7,192) for j in (7,192)]
    au = np.logical_or.reduce(corners)
    peak = np.unravel_index(current.argmax(),current.shape)
    def disk(point, radius):
        return np.hypot(y-point[0], x-point[1]) <= radius
    masks = {'Au':au, 'Co':disk(peak,5)}
    for i,(sy,sx) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
        region = ((y-100)*sy>10)&((x-100)*sx>10)&(np.hypot(y-100,x-100)>50)
        p = np.unravel_index(np.where(region,current,-1).argmax(),current.shape)
        print('lobe',i,p)
        masks['L'+str(i)] = disk(p,6)
    masks.update({'corner'+str(i):m for i,m in enumerate(corners)})
    curves = {key:np.zeros(len(z)) for key in masks}
    for key in ('F_pN','U_eV'):
        result.create_dataset(key,df.shape,dtype='f4',chunks=(10,10,len(z)))
    result['z_A'] = z
    result['current_nA'] = current
    for name,m in masks.items():
        result['mask_'+name] = m
        print(name, m.sum(),current[m].mean())
    for j in range(0,200,40):
        block = df[j:j+40].astype(float)
        for key,m in masks.items():
            curves[key] += block[m[j:j+40]].sum(axis=0)/m.sum()
        if j == 0:
            # Read opposite corners once so the background is available in streaming mode.
            ref = np.concatenate([block[au[:40]],df[-15:][au[-15:]]]).mean(axis=0)
            result['Au_Hz'] = ref
            bg,ub = invert(ref,*args)
            result['Au_pN'],result['Au_eV'] = bg,ub
            bgpred = forward(bg,*args)
            sums = np.zeros((2,3))
        for i in range(0,40,5):
            raw = block[i:i+5]
            force,energy = invert(raw,*args)
            sl = slice(j+i,j+i+5)
            result['F_pN'][sl] = force-bg
            result['U_eV'][sl] = energy-ub
            pred = forward(force,*args)
            for n,(signal,model) in enumerate([(raw,pred),(raw-ref,pred-bgpred)]):
                obs = signal[...,:model.shape[-1]]
                sums[n] += [np.sum((obs-model)**2),np.sum(obs**2),obs.size]
        print(j+40,'rows',time.perf_counter()-start,flush=True)
    np.testing.assert_allclose(ref,curves['Au'])
    print('raw/diff rms Hz, relative L2',np.sqrt(sums[:,0]/sums[:,2]),np.sqrt(sums[:,0]/sums[:,1]))
    for key,d in curves.items():
        result['df_'+key] = d
        f,u = invert(d-ref,*args)
        print(key,'F0,min, Umin meV,zmin, U0 at cuts 20/25/30 A (meV)',f[0],f.min(),u.min()*1000,z[u.argmin()],
              [round(float(invert((d-ref)[:n],*args)[1][0]*1000),3) for n in (2001,2501,3001)])
    print('Au',bg[0],ub[0], 'wall',time.perf_counter()-start)
