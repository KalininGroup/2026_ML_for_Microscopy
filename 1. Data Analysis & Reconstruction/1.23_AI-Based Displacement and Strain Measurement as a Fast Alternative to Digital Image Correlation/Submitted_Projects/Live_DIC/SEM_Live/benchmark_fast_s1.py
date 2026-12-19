"""Interleaved S1 comparison using the three-way benchmark protocol."""
from benchmark_three import cases,cpu,run,prepare,coords,cv,np,csv,now,Path,SimpleNamespace,S1
from semlive.tiles import TileCache
from semlive.analysis import Monitor
from unittest.mock import patch
import os,gc
out=Path('review/fast_s1')

def bench():
    cpu(4)
    models=[SimpleNamespace(estimator=S1(fast=flag),quality=lambda *args:dict(dummy=np.zeros(args[2]['valid'].shape,'u1'))) for flag in (False,True)]
    out.mkdir(exist_ok=True,parents=True)
    with (out/'pairs.csv').open('w',newline='') as fp:
        w=None
        for key,a,b,mask,truth,coarse,reps in cases():
            if coarse:continue
            h,width=a.shape
            xy=coords(a.shape,10)
            valid=cv.erode(mask.astype('u1'),np.ones((53,53),'u1'))[::10,::10].astype(bool)
            valid&=((xy>=26)&(xy<np.float32([width,h])-26)).all(-1)
            trackers=[]
            setup=[]
            for model in models:
                t=now()
                trackers.append(prepare(model.estimator,a))
                setup.append(1000*(now()-t))
            for j in range(-1 if reps>1 else 0,reps):
                idx=j if reps>1 else int(key[-1])
                results={}
                for i in ([0,1] if idx%2==0 else [1,0]):
                    results[i]=run(a,b,mask,xy,valid,models[i],trackers[i],'CNN')
                old,new=[results[i][0] for i in range(2)]
                row=dict(case=key,rep=j,baseline=results[0][1]['ms'],fast=results[1][1]['ms'],
                         prep_old=setup[0],prep_fast=setup[1],reserved_mib=0,tiles=0)
                cache=trackers[1]
                if isinstance(cache,TileCache):
                    row.update(reserved_mib=cache.reserved/1024**2,tiles=len(cache.tiles))
                for k in ('valid','strain_valid','uv','strain','principal','max_shear'):
                    row[k+'_equal']=np.array_equal(old[k],new[k],equal_nan=True)
                    if old[k].dtype!=bool:
                        row[k+'_max']=np.nanmax(abs(old[k]-new[k]))
                if w is None:
                    w=csv.DictWriter(fp,fieldnames=row.keys());w.writeheader()
                w.writerow(row);fp.flush()
                print(key,j,round(row['baseline']),round(row['fast']),row['uv_max'],row['strain_max'],row['tiles'],flush=True)
            del trackers,cache
            gc.collect()

if __name__=='__main__':bench()

