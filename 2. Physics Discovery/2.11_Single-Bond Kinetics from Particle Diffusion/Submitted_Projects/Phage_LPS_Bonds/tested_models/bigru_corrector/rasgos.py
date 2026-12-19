"""Rasgos salientes de posición; ninguna función lee etiquetas."""
from pathlib import Path
import numpy as np
import pandas as pd
from comun import write, read

FEATURES=['dx','dy','log1p_r2','log_dt','gap','mobility_5','mobility_15','mobility_45','turn_cos','log_age','movie_fraction','first','observed','log_normalized_step','log_scale']+[f'local_{i}' for i in range(1,7)]+[f'logp_{i}' for i in range(1,7)]
CHANNELS={'A1':list(range(13)), 'A2':list(range(15)), 'A3':list(range(27))}

def make_features(frame, prob, local, scales, params):
    frame=frame.sort_values(['track_id','frame']).reset_index(drop=True)
    n=len(frame)
    if prob.shape!=(n,6) or local.shape!=(n,6):raise ValueError('Posteriores desalineados')
    parts=[];tracks=[];offset=0;dt0=float(params['dt_s']);movie_s=float(params['n_frames'])*dt0
    D1=1/(1/float(params['D_anchor'])+float(params['off']))
    for ti,(tid,g) in enumerate(frame.groupby('track_id',sort=False)):
        xy=g[['x_um','y_um']].to_numpy(float);t=g.frame.to_numpy(float)*dt0;m=len(g)
        dx=np.zeros((m,2));dx[:-1]=np.diff(xy,axis=0)
        dt=np.r_[np.diff(t),dt0];r2=(dx*dx).sum(1)
        if (dt<=0).any():raise ValueError('Tiempo no creciente')
        mob=r2/(4*dt);mob[-1]=np.nan
        smooth=[np.log(np.maximum(pd.Series(mob).rolling(w,center=True,min_periods=1).mean().fillna(0).to_numpy(),1e-8)) for w in [5,15,45]]
        turn=np.zeros(m)
        if m>2:turn[1:-1]=(dx[1:-1]*dx[:-2]).sum(1)/np.maximum(np.sqrt(r2[1:-1]*r2[:-2]),1e-12)
        first=np.zeros(m);first[0]=1;e=max(float(scales[ti]),1e-10)
        normalized=np.log(np.maximum(r2/(4*dt*e*D1),1e-8));normalized[-1]=0
        logp=np.log(np.maximum(prob[offset:offset+m],1e-30))
        x=np.column_stack([dx,np.log1p(r2),np.log(dt),dt>dt0*1.01,*smooth,turn,np.log1p(t-t[0]),t/max(movie_s,dt0),first,np.ones(m),normalized,np.full(m,np.log(e)),local[offset:offset+m],logp])
        if not np.isfinite(x).all():raise FloatingPointError('Features no finitas')
        parts.append(x.astype(np.float32));tracks.append(dict(track_id=int(tid),start=offset,stop=offset+m));offset+=m
    return np.concatenate(parts),tracks

def save_domain(destination, frame, params, full, origin, target=None, extra=None):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    if target is not None and origin!='synthetic':raise ValueError('Solo se permite guardar objetivos sintéticos en prepared')
    x,tracks=make_features(frame,full['prob'],full['local'],full['escala'],params)
    np.save(destination/'X.npy',x);np.save(destination/'P.npy',full['prob'].astype(np.float32))
    frame[['track_id','frame']].to_parquet(destination/'keys.parquet',index=False)
    if target is not None:
        y=np.asarray(target,dtype=np.int16)-1
        if len(y)!=len(x) or (y<0).any() or (y>=6).any():raise ValueError('Estados sintéticos inválidos')
        np.save(destination/'y_synthetic.npy',y)
    meta=dict(origin=origin,positions=len(frame),tracks=tracks,features=FEATURES,params=params,**(extra or {}))
    write(destination/'meta.json',meta);return meta

def load_domain(folder, training=False):
    folder=Path(folder);m=read(folder/'meta.json')
    if training and m['origin']!='synthetic':raise ValueError('Entrenamiento rechazado: objetivos reales no permitidos')
    return dict(meta=m,X=np.load(folder/'X.npy',mmap_mode='r'),P=np.load(folder/'P.npy',mmap_mode='r'),y=np.load(folder/'y_synthetic.npy',mmap_mode='r') if training else None)
