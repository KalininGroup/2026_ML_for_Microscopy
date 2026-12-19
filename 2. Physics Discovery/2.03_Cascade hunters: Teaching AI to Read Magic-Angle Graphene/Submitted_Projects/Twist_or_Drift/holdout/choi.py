"""Third-device transfer analysis. Prediction and comparison are separate commands."""
from pathlib import Path
import numpy as np
import sys,argparse,hashlib,json,datetime
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'extension'))
from analyze_real import dump,folds,Library,decode,fit_maps_multi,select,CONFIG
from chreal.engine import Search
from chreal.realfit import estimate,blocks
from cascade_hunters.io import data_dir
from cascade_hunters._pseudoexp import broaden

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def origin():return data_dir()/'experiment'/'choi2021natphys'
class SiteLibrary(Library):
    def rows(self,k,T_exp,V_mod,sigma_E,r_cf):
        if r_cf==-1:
            with np.errstate(over='ignore'):
                return broaden(self.items[k]['Ac'],self.w,T_exp,V_mod,sigma_E)
        return super().rows(k,T_exp,V_mod,sigma_E,r_cf)

def measurements():
    with np.load(origin()/'fig4a.npz',allow_pickle=False) as src:
        p={k:src[k].astype(float) for k in ('bias','gate','didv')}
    # Instrument constants transcribed from the redacted instrument record.
    p.update(V_cnp=(-4.88+5.41)/2.,dV=(5.41+4.88)/8.,T_K=.4)
    for k,i in [('bias',0),('gate',1)]:
        order=np.argsort(p[k]);p['didv']=np.take(p['didv'],order,axis=i)
        p[k]=p[k][order]
        assert (np.diff(p[k])>0).all()
    assert np.isfinite(p['didv']).all()
    return p

def fit(lib,dev,wide,rms):
    p=measurements()
    b,g,X,nu=select(p)
    W=folds(nu)
    r=tuple(CONFIG['r_cf'])+((.6,1.,2.,5.,20.,-1.) if wide else ())
    G=Search(b,g,p['V_cnp'],p['dV'],p['T_K'],np.sqrt(2.) if rms else 1.,
             r_cf=r,dVcnp=p['dV']*np.linspace(-.20,.20,17),dV_rel=np.linspace(-.08,.08,17))
    R=fit_maps_multi(lib,G,X[None],W,devices=dev,topk=32,dtype=np.float32 if dev is not None else np.float64)
    Z=R['tk_col'][:,0,0]
    means=estimate(Z,lib.labels(),blocks(nu,.25),2000,20261217)
    cases=[]
    for j in range(3):
        i=int(R['tk_tot'][:,j,0,0].argmin())
        z=R['tk_col'][i,j,0,0]
        cfg=R['tk_cfg'][i,j,0,0]
        params=decode(G,cfg)
        if params['r_cf']==-1:params['r_cf']='pure c'
        lim=[k for k,options in [('dE0',G.shifts[:,0]),('gamma_tip',G.shifts[:,1]),
              ('V_cnp',G.maps[:,0]),('dV_per_nu',G.maps[:,1])] if params[k] in (options.min(),options.max())]
        if params['sigma_E']==max(CONFIG['sigma_E']):lim.append('sigma_E')
        if params['r_cf'] in (0.,'pure c' if wide else .3):lim.append('r_cf')
        cases.append(dict(candidate=lib.names[i],point=lib.labels()[i].tolist(),fit=params,boundaries=lim,
                          train=float(np.average(z,weights=W[j])),test=float(np.average(z,weights=W[3-j if j else 0]))))
    assert np.allclose(means['best'],cases[0]['point'])
    return dict(shape=list(X.shape),columns=W.sum(1).astype(int).tolist(),assumed_peak_mV=G.V_mod,
                estimate=means,full=cases[0],folds=cases[1:],heldout=.5*(cases[1]['test']+cases[2]['test']))

def predict(a):
    assert not (a.out/'receipt.json').exists()
    dev=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    lib=SiteLibrary()
    assert len(lib)==86
    keys=[];data={}
    start=utc()
    for rms in (False,True):
        for wide in (False,True):
            k=('expanded' if wide else 'primary')+('_rms' if rms else '_peak')
            keys.append(k)
            print(utc(),'starting',k,flush=True)
            data[k]=fit(lib,dev,wide,rms)
    dst=a.out/'locked.json'
    dump(dst,dict(primary=keys[0],dataset='choi2021natphys',panel='fig4a',
                  sign_convention='Positive conductor response, subtract affine column background and normalize',results=data))
    receipt=dict(started=start,locked_utc=utc(),sha256=sha(dst),input_sha256=sha(origin()/'fig4a.npz'),
                 code_sha256=sha(Path(__file__)),protocol_sha256=sha(HERE/'CHOI.md'),devices=a.devices)
    with (a.out/'receipt.json').open('x') as out:json.dump(receipt,out,indent=2)
    print(receipt)
    for k,z in data.items():print(k,z['estimate']['mean'],z['full']['train'],z['heldout'])

def compare(a):
    rec=json.loads((a.out/'receipt.json').read_text())
    path=a.out/'locked.json'
    assert sha(path)==rec['sha256']
    info=json.loads(path.read_text())
    dataset=json.loads((origin()/'meta.json').read_text())
    angle=dataset.get('panels',{}).get('fig4a',{}).get('twist_angle_deg',dataset.get('twist_angle_deg'))
    assert angle is not None,'No twist_angle_deg in this copy of the metadata.'
    if isinstance(angle,dict):
        angle=angle.get('value',angle.get('central',angle))
    theta=float(angle)
    results={}
    for k,z in info['results'].items():
        e=z['estimate']; x=float(e['mean'][0])
        results[k]=dict(theta=x,bootstrap_sd=e['sd_boot'][0],error=x-theta,abs_error=abs(x-theta),
                        misfit=z['full']['train'],heldout=z['heldout'],selected_r=z['full']['fit']['r_cf'])
    save=dict(prediction_sha256=rec['sha256'],compared_utc=utc(),angle=theta,results=results)
    dump(a.out/'postseal.json',save)
    print(json.dumps(save))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['predict','compare'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    (predict if args.stage=='predict' else compare)(args)
