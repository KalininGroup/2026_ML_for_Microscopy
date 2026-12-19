"""Forward model of relative AFM motion under a prescribed stage temperature. No hardware access."""
from pathlib import Path
import argparse, csv, hashlib, json, os, sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS',
             'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
import scipy
from physics import (apparatus, readings, modes, exact, independent_balance, require,
                     LEFT, RIGHT, HEAD, MOUNT, PLATE, CORNERS, BIAS, LAG)
from raster import (bytes_at, digest, programme, surface, trajectory, acquire, summarize,
                    interpolate, rms)

INPUT=ROOT/'inputs'/'standard'
def stamp(filename):
    with filename.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def source_id():
    return {f:stamp(ROOT/f) for f in ('physics.py','raster.py','twin.py','example_inputs.py')}

def write(path,obj):
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)

def arrays(path,d):
    with path.open('xb') as f:np.savez(f,**d)

def columns(path,table):
    names=list(table)
    require(len(set(np.size(table[k]) for k in names))==1,'Unequal output column lengths.')
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(names)
        for row in zip(*(np.ravel(table[k]) for k in names)):
            w.writerow([format(float(x),'.13g') for x in row])

def manifest(folder,name,names):
    with (folder/name).open('x',encoding='ascii') as f:
        for n in names:print(stamp(folder/n),n,sep='  ',file=f)

def verify(folder,name):
    f=folder/name
    require(f.is_file() and not f.is_symlink(),'Missing or unsafe manifest.')
    seen=set()
    for record in f.read_text(encoding='ascii').splitlines():
        h,n=record.split('  ',1)
        p=folder/n
        require(n not in seen and p.resolve().is_relative_to(folder.resolve()) and
                not p.is_symlink() and p.is_file() and stamp(p)==h,'Changed or missing output '+n)
        seen.add(n)
    require(bool(seen),'Empty manifest.')
    return seen

def compute(prog,H,times,pitch,channels):
    net=apparatus()
    t=np.arange(int(prog[-1,0])+1,dtype=float)
    X=exact(net,prog,t)
    Y=X@net.P
    sensor=readings(X,channels)
    stage=np.interp(t,*prog.T)
    motion=(exact(net,prog,times.ravel())@net.P).reshape((*times.shape,3))
    maps=acquire(H,times,pitch,motion)
    metrics=summarize(maps)
    plateau=np.flatnonzero(stage==stage.max())
    start,stop=int(plateau[0]),int(plateau[-1])
    delta=Y[stop]-Y[start]
    metrics.update(plateau_start_s=start,plateau_end_s=stop,hold_duration_s=stop-start,
                   hold_change_xyz_nm=delta.tolist(),hold_motion_norm_nm=float(np.linalg.norm(delta)),
                   end_xyz_nm=Y[-1].tolist(),end_head_K=float(X[-1,HEAD]),
                   final_corner_mean_K=float(X[-1,list(CORNERS.values())].mean()))
    checks=independent_balance(net,prog)
    # Same field and trajectory, numerical timing sensitivities only.
    finer=np.arange(4*int(t[-1])+1)/4
    alt=exact(net,prog,finer)@net.P
    checks['interpolation']={}
    for stride,label in [(2,'0.5s'),(1,'0.25s')]:
        coarse=interpolate(finer[::stride],alt[::stride],times)
        image=acquire(H,times,pitch,coarse)['distorted_nm']
        checks['interpolation'][label]=dict(max_xyz_nm=float(np.linalg.norm(coarse-motion,axis=-1).max()),
                                            image_rms_nm=rms(image-maps['distorted_nm']))
    checks['thermal_mode_timescale_s']=[float(1/r) for r in modes(net)[0]]
    trace=dict(time_s=t,stage_K=stage,holder_mean_K=X[:,:PLATE].mean(axis=1),support_left_K=X[:,LEFT],
               support_right_K=X[:,RIGHT],head_K=X[:,HEAD],mount_K=X[:,MOUNT],
               dx_nm=Y[:,0],dy_nm=Y[:,1],dz_nm=Y[:,2])
    for idx,name in enumerate(channels):trace['sensor_'+name+'_K']=sensor[:,idx]
    history=dict(**trace,state_rise_K=X,programme=prog,sensor_channels=np.array(channels),
                 raster_pitch_nm=np.array(pitch))
    return history,trace,maps,metrics,checks

def simulate(folder,programme_file,surface_file,raster_file,pitch,channels):
    stage_data=bytes_at(programme_file,32000)
    raster_data=bytes_at(raster_file,8_000_000)
    height_data=bytes_at(surface_file,9_000_000)
    prog=programme(stage_data)
    times=trajectory(raster_data,prog[-1,0],pitch)
    height=surface(height_data)
    require(min(height.shape)>=min(times.shape),'Reference surface too small.')
    setup=dict(scope='Prescribed model. Forward simulation only. No physical validation.',
               ambient_C=20,pitch_nm=pitch,sensors=channels,
               inputs={'programme':digest(stage_data),'raster':digest(raster_data),'height':digest(height_data)},
               code=source_id(),numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0],
               sensor_lag_s=[float(LAG[list(CORNERS).index(k)]) for k in channels],
               sensor_bias_K=[float(BIAS[list(CORNERS).index(k)]) for k in channels])
    folder.mkdir(exist_ok=False)
    write(folder/'setup.json',setup)
    tr,trace,maps,metrics,quality=compute(prog,height,times,pitch,channels)
    arrays(folder/'trajectory.npz',maps)
    arrays(folder/'response.npz',tr)
    columns(folder/'response.csv',trace)
    index=np.argsort(times,axis=None)
    rows,cols=np.unravel_index(index,times.shape)
    sampled={k:v.ravel()[index] for k,v in maps.items()}
    columns(folder/'trajectory.csv',dict(row=rows,column=cols,time_s=sampled.pop('time_s'),**sampled))
    write(folder/'metrics.json',metrics)
    write(folder/'checks.json',quality)
    names=['setup.json','trajectory.npz','response.npz','response.csv','trajectory.csv','metrics.json','checks.json']
    manifest(folder,'numeric.sha256',names)
    require(verify(folder,'numeric.sha256')==set(names),'Incomplete computation.')

def result(folder):
    names=verify(folder,'numeric.sha256')
    require({'response.npz','trajectory.npz','metrics.json','setup.json','checks.json'}<=names,'Required files missing.')
    def load(fname):
        with np.load(folder/fname,allow_pickle=False) as a:return {k:a[k] for k in a.files}
    j=lambda n:json.loads((folder/n).read_text())
    return load('response.npz'),load('trajectory.npz'),j('metrics.json'),j('setup.json')

def compare(a,b):
    tr0,mp0,m0,c0=a
    tr1,mp1,m1,c1=b
    for k in ('height','raster'):require(c0['inputs'][k]==c1['inputs'][k],'Paired inputs changed.')
    require(c0['code']==c1['code'] and c0['sensors']==c1['sensors'],'Instrument or sensor settings changed.')
    require(m0['hold_duration_s']==64 and m1['hold_duration_s']==112,'Wrong hold durations.')
    require(np.array_equal(mp0['reference_nm'],mp1['reference_nm']),'Different original surfaces.')
    ix=tr0['time_s']<=112
    mx=mp0['time_s']<=112
    require(mx.any() and (~mx).any(),'Common raster prefix absent.')
    tmp=max(float(np.max(abs(tr0[key][ix]-tr1[key][ix]))) for key in ('state_rise_K','dx_nm','dy_nm','dz_nm',*[f'sensor_{k}_K' for k in c0['sensors']]))
    pix=float(np.max(abs(mp0['distorted_nm'][mx]-mp1['distorted_nm'][mx])))
    require(tmp<1e-8 and pix<1e-8,'Unexpected difference before the programme split.')
    return dict(first='A',reserved='B',shared_trace_max_abs_in_native_units=tmp,
                shared_prefix_pixels=int(mx.sum()),shared_prefix_max_abs_nm=pix,
                raster_change_rms_nm=rms(mp1['distorted_nm']-mp0['distorted_nm']),
                B_minus_A={k:m1[k]-m0[k] for k in ('hold_duration_s','hold_motion_norm_nm','xyz_rms_nm',
                           'peak_xyz_nm','height_rms_nm','lateral_height_rms_nm','vertical_height_rms_nm')})

def safe_output(path):
    require(not path.is_symlink() and not path.exists() and path.parent.is_dir(),
            'Choose a fresh output folder with an existing parent.')
    path=path.resolve()
    require(not path.is_relative_to(ROOT),'Choose an output folder outside the software directory.')
    return path

def demo(out):
    verify(ROOT,'inputs.sha256')
    out.mkdir()
    for key in ('A','B'):
        if key=='B':verify(out/'A','numeric.sha256')
        simulate(out/key,INPUT/(key+'.csv'),INPUT/'surface.npy',INPUT/'raster.csv',16.,list(CORNERS))
        print('Sealed numeric outputs',key,stamp(out/key/'numeric.sha256'),flush=True)
    a,b=result(out/'A'),result(out/'B')
    write(out/'comparison.json',compare(a,b))
    manifest(out,'pair.sha256',['A/numeric.sha256','B/numeric.sha256','comparison.json'])
    verify(out,'pair.sha256')

def render(src,out):
    # Recheck numerical receipts before the visualization step.
    if (src/'pair.sha256').exists():
        verify(src,'pair.sha256'); runs={'A':result(src/'A'),'B':result(src/'B')}
    else:runs={'custom':result(src)}
    out.mkdir(exist_ok=False)
    from plots import reports
    names=reports(runs,out)
    write(out/'plot_source.json',dict(code=stamp(ROOT/'plots.py'),numeric_record=stamp(src/('pair.sha256' if len(runs)==2 else 'numeric.sha256'))))
    names.append('plot_source.json')
    manifest(out,'plots.sha256',names)
    verify(out,'plots.sha256')

def main():
    if not __debug__:raise ValueError('Keep Python assertions enabled.')
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=p.add_subparsers(required=True,dest='command')
    d=sub.add_parser('demo',help='run the two fixed thermal histories in sequence')
    u=sub.add_parser('run',help='one own compatible thermal simulation')
    v=sub.add_parser('plot',help='draw a previously computed, trusted result')
    for parser in (d,u,v):parser.add_argument('--out',type=Path,required=True)
    for flag in ('programme','surface','raster'):u.add_argument('--'+flag,type=Path,required=True)
    u.add_argument('--pitch-nm',type=float,required=True)
    u.add_argument('--sensors',nargs='+',choices=tuple(CORNERS),default=list(CORNERS))
    v.add_argument('--results',type=Path,required=True)
    q=p.parse_args();dest=safe_output(q.out)
    if q.command=='demo':demo(dest)
    elif q.command=='run':
        require(1<=len(q.sensors)<=4 and len(set(q.sensors))==len(q.sensors),'Choose 1–4 distinct sensors.')
        simulate(dest,q.programme,q.surface,q.raster,q.pitch_nm,q.sensors)
    else:render(q.results,dest)
    print('Completed',q.command,dest.name)
if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,ArithmeticError,OSError,KeyError,TypeError,csv.Error,EOFError) as e:
        print('Withheld.',str(e),file=sys.stderr);sys.exit(2)
