"""Independent checks of deterministic outputs. No thermal solver invocation or new observations."""
import os,sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import hashlib,math,json
import numpy as np
HERE=Path(__file__).resolve().parent
SIM=HERE/'numeric';APP=HERE/'software'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(folder,name):
    for row in (folder/name).read_text().splitlines():
        h,rel=row.split('  ',1)
        p=folder/rel
        assert not p.is_symlink() and p.resolve().is_relative_to(folder.resolve()) and sha(p)==h,rel

def near(a,b,eps=2e-9):
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a,b,rtol=0,atol=eps)

def validate(tag):
    folder=SIM/tag
    check(folder,'numeric.sha256')
    meta=json.loads((folder/'setup.json').read_bytes())
    for name,h in meta['code'].items():assert sha(APP/name)==h
    records={key:APP/'inputs/standard'/n for key,n in [('programme',tag+'.csv'),('raster','raster.csv'),('height','surface.npy')]}
    assert {k:sha(v) for k,v in records.items()}==meta['inputs']
    m=json.loads((folder/'metrics.json').read_bytes())
    qa=json.loads((folder/'checks.json').read_bytes())
    assert m['samples']==16384
    assert 0<=qa['max_energy_residual_J']<1e-8 and 0<=qa['max_method_delta_K']<1e-8
    assert 0<=m['height_recomposition_residual_nm2']<1e-9
    for term in ('max_xyz_nm','image_rms_nm'):
        assert 0<=qa['interpolation']['0.25s'][term]<qa['interpolation']['0.5s'][term]
    with np.load(folder/'response.npz',allow_pickle=False) as a:states={k:a[k] for k in a.files}
    with np.load(folder/'trajectory.npz',allow_pickle=False) as a:maps={k:a[k] for k in a.files}
    endpoints=112 if tag=='A' else 160
    assert states['state_rise_K'].shape==(257,40)
    t=np.arange(257)
    stage=np.interp(t,[0,48,endpoints,endpoints+72,256],[0,10,10,0,0])
    near(stage,states['stage_K'])
    assert m['hold_duration_s']==endpoints-48
    a=states['state_rise_K']
    assert np.min(a)>-1e-9 and np.max(a)<=10+1e-9
    for i,key in enumerate(('support_left_K','support_right_K','head_K','mount_K'),36): near(a[:,i],states[key])
    corners=a[:,[0,8,27,35]]
    mean=corners.mean(1)
    h=a[:,38];b=a[:,39];gap=a[:,36]-a[:,37];diff=corners[:,0]-corners[:,3]
    X=3.1*mean + 2.6*(mean-h) + 15*gap + 1.2*diff + .9*(h-b) + .4*(b-mean)
    Y=-1.5*mean + 3*(mean-h) - 8*gap + 2*diff - .6*(h-b) - .8*(b-mean)
    Z=.55*mean - .4*(mean-h) + 1.2*gap + .2*diff + .2*(h-b) + .2*(b-mean)
    for d,k in zip([X,Y,Z],('dx_nm','dy_nm','dz_nm')):near(d,states[k])
    xyz=np.stack([X,Y,Z],axis=1)
    near(xyz[-1],m['end_xyz_nm'])
    near(xyz[endpoints]-xyz[48],m['hold_change_xyz_nm'])
    near(np.linalg.norm(xyz[endpoints]-xyz[48]),m['hold_motion_norm_nm'])
    cap=np.r_[np.full(36,.1035),.27,1.77,.655,2.075]
    near(a[-1]@cap,qa['final_stored_J'])
    near(a[-1]@cap,qa['stage_net_J']-qa['ambient_removed_J'])
    sensor_names=['SW','SE','NW','NE']
    assert list(states['sensor_channels'])==sensor_names and meta['sensors']==sensor_names
    for i,(key,lag,bias) in enumerate(zip(sensor_names,[1.2,1.9,2.6,3.3],[.04,-.05,.03,-.02])):
        r=math.exp(-1/lag)
        projected=np.convolve(corners[1:,i],(1-r)*r**np.arange(256))[:256]
        near(np.r_[0.,projected]+bias,states['sensor_'+key+'_K'])
    row,col=np.indices((128,128));time=96+row*1.25+1.05*(col+.5)/128
    near(maps['time_s'],time)
    near(maps['x_nm'],16*(col-63.5))
    near(maps['y_nm'],16*(row-63.5))
    u=col+80+maps['dx_nm']/16;v=row+80+maps['dy_nm']/16
    terrain=np.load(records['height'],allow_pickle=False)
    near(terrain[80:208,80:208],maps['reference_nm'])
    # Bilinear reconstruction via explicit weights, independent of scipy.ndimage.
    i,j=np.floor(v).astype(int),np.floor(u).astype(int)
    assert min(i.min(),j.min())>=0 and max(i.max(),j.max())+1<288
    x,y=u-j,v-i
    shifted=(1-y)*((1-x)*terrain[i,j]+x*terrain[i,j+1])+y*((1-x)*terrain[i+1,j]+x*terrain[i+1,j+1])
    near(shifted-maps['reference_nm'],maps['lateral_effect_nm'])
    near(shifted+maps['vertical_effect_nm'],maps['distorted_nm'])
    err=maps['distorted_nm']-maps['reference_nm']
    near(err,maps['difference_nm'])
    magnitude=np.sqrt(maps['dx_nm']**2+maps['dy_nm']**2+maps['vertical_effect_nm']**2)
    near(np.linalg.norm(err)/128,m['height_rms_nm'])
    near(np.linalg.norm(magnitude)/128,m['xyz_rms_nm'])
    near(magnitude.max(),m['peak_xyz_nm'])
    near(np.mean(err**2),m['vertical_height_rms_nm']**2 + m['lateral_height_rms_nm']**2 +
         m['twice_lateral_vertical_product_nm2'])
    for file,values in [('response.csv',states),('trajectory.csv',maps)]:
        x=np.genfromtxt(folder/file,delimiter=',',names=True)
        assert len(x)==(257 if file=='response.csv' else 16384)
        for key in x.dtype.names:
            expected={'row':row,'column':col}.get(key) if key in ('row','column') else values[key]
            near(x[key],expected.ravel())
    print(tag, 'PASS 257 time samples, 4 sensors, 16384 pixels, XYZ, heat balance and signed height components')
    return states,maps,m

def main():
    if not __debug__:raise RuntimeError('Use assertions.')
    check(APP,'inputs.sha256');check(SIM,'pair.sha256')
    a,b=validate('A'),validate('B')
    near(a[0]['state_rise_K'][:113],b[0]['state_rise_K'][:113])
    d=a[1]['distorted_nm']-b[1]['distorted_nm']
    q=a[1]['time_s']<=112
    facts=json.loads((SIM/'comparison.json').read_bytes())
    assert q.sum()==facts['shared_prefix_pixels']==1658
    near(d[q],0);near(np.linalg.norm(d)/128,facts['raster_change_rms_nm'])
    for k,v in facts['B_minus_A'].items():near(b[2][k]-a[2][k],v)
    check(HERE/'plots','plots.sha256')
    check(HERE/'plateau','hold.sha256')
    h=json.loads((HERE/'plateau/hold-facts.json').read_bytes())
    source=json.loads((HERE/'plots/plot_source.json').read_bytes())
    assert source['code']==sha(APP/'plots.py') and source['numeric_record']==h['numerical_pair']==sha(SIM/'pair.sha256')
    sensors=['sensor_'+name+'_K' for name in ('SW','SE','NW','NE')]
    near(h['sensor_changes_K'],np.array([b[0][s][160]-a[0][s][112] for s in sensors]))
    near(h['x_change_nm'],b[0]['dx_nm'][160]-a[0]['dx_nm'][112])
    near(h['left_minus_right_x_contribution_nm'],15*((b[0]['support_left_K'][160]-b[0]['support_right_K'][160])-
                                                  (a[0]['support_left_K'][112]-a[0]['support_right_K'][112])))
    print('PASS pair, common prefix, thermal endpoint decomposition, all plot manifests and provenance')
if __name__=='__main__':main()
