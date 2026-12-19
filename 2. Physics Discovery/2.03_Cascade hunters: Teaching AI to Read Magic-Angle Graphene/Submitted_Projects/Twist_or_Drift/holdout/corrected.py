"""Transfer a locked CT-QMC calibration to Choi without loading any measured angle."""
from pathlib import Path
import numpy as np
import sys,json,argparse
from choi import SiteLibrary,fit,sha,dump,origin,utc
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from transfer_library import library_specs,corrected_library,load_fits

LABELS=('primary_peak','primary_rms','expanded_peak','expanded_rms')
def run(a):
    dev=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    specs=library_specs(load_fits(a.fits))
    specs.update(half=('C1',[.5]),quarter_off=('C1',[.75]))
    folder=a.out;folder.mkdir(parents=True,exist_ok=True)
    evidence=json.loads((a.original/'receipt.json').read_text())
    p=a.original/'locked.json'
    assert sha(p)==evidence['sha256']
    assert sha(origin()/'fig4a.npz')==evidence['input_sha256']
    locked=json.loads(p.read_text())['results']
    data={}
    for name,spec in specs.items():
        raw=corrected_library(spec)
        assert len(raw)==86
        t=SiteLibrary(names=[])
        assert np.array_equal(t.w,raw.w)
        t.items=raw.items
        for variant in LABELS:
            dest=folder/(name+'_'+variant+'.json')
            if not dest.exists():
                print(utc(),'starting',name,variant,flush=True)
                rec=fit(t,dev,variant.startswith('expanded'),variant.endswith('rms'))
                dump(dest,dict(field=variant,model=name,spec=spec,result=rec,transform_sha256=sha(a.fits)))
            z=json.loads(dest.read_text())
            assert z['field']==variant and z['model']==name and z['spec']==json.loads(json.dumps(spec))
            assert z['transform_sha256']==sha(a.fits)
            result=z['result']
            if name=='original':
                for j,u in enumerate(result['folds']):
                    assert abs(u['test']-locked[variant]['folds'][j]['test'])<2e-6
                    assert u['candidate']==locked[variant]['folds'][j]['candidate']
            rec={k:result[k] for k in ('full','folds','heldout')}
            rec['gains']=[u['test']-v['test'] for u,v in zip(locked[variant]['folds'],result['folds'])]
            rec['gain']=float(np.mean(rec['gains']))
            assert abs(rec['gain']-locked[variant]['heldout']+result['heldout'])<1e-8
            data.setdefault(variant,{})[name]=rec
            print(name,variant,rec['gain'],flush=True)
    key='C2@11.6'
    main=data['primary_peak'][key]
    passes=bool(min(main['gains'])>0 and main['gain']>=.01 and all(row[key]['gain']>0 for row in data.values()))
    dump(folder/'summary.json',dict(decision=passes,model=key,models=specs,tests=data,transform_sha256=sha(a.fits),
         original_sha256=sha(p),input_sha256=sha(origin()/'fig4a.npz')))
    print('main',main['gain'],main['gains'],passes)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--devices',default='0,1,2,3')
    for k in ('fits','out','original'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
