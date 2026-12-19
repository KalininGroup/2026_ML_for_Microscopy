"""Independent arithmetic and feature audit, supplementary to the frozen protocol.
Use the frozen dependencies. No parameter selection and no call to the study model.
Francisco Angulo de Lafuente, MIT.
"""
import bootstrap_paths
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
from scipy.ndimage import convolve
from scipy.special import expit
from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import match_coordinates

def independent_features(result):
    pts=result['xy']
    raw=np.pad(np.clip(result['processed'],0.,1.).astype(np.float32),4,mode='reflect')
    tiles=np.array([raw[y:y+9,x:x+9] for x,y in np.rint(pts).astype(int)],dtype='float32').reshape(-1,9,9)
    i,j=np.indices((9,9))
    dist=np.maximum(np.abs(i-4),np.abs(j-4))
    features=[result['confidence'],np.repeat(result['image_confidence'],len(pts))]
    for r in range(5):
        a=tiles[:,dist==r].astype(float)
        features.extend([np.mean(a,axis=1),np.std(a,axis=1)])
        features.extend(np.mean(a>=t,axis=1) for t in (0.25,0.5,0.75))
    kernel=np.ones((1,3,3),dtype=np.int16)
    kernel[0,1,1]=0
    for t in (0.25,0.50,0.75):
        lives=(tiles>=t).astype(np.int16)
        n=convolve(lives,kernel,mode='constant',cval=0)
        born=(n==3)|((lives==1)&(n==2))
        features.extend(born[:,dist==r].astype('float32').mean(1) for r in range(4))
    return np.column_stack(features)

def reconstruct(matrix,params):
    k=len(params['coefficients'])
    z=(matrix[:,:k]-np.array(params['mean']))/np.array(params['scale'])
    p=expit(np.sum(z*params['coefficients'],axis=1)+params['intercept'])
    return p,z

def audit(base,folder,dest,stage='pilot',with_fit=False):
    started=time.perf_counter()
    d=Path(folder)/stage
    with (d/'images.csv').open(newline='',encoding='utf-8') as f:
        images=list(csv.DictReader(f))
    lookup={r['image_id']:r for r in read_manifest(base)}
    with np.load(d/'columns.npz',allow_pickle=False) as archive:
        cols={k:archive[k] for k in archive.files}
    model=json.loads((d.parent/'pilot'/'readout.json').read_text())
    params=model['models']
    result={}
    if with_fit:
        xs=[];ys=[];sw=[]
        for r in sorted(lookup.values(),key=lambda r:r['image_id'],reverse=True):
            if r['group_id'] not in model['groups']: continue
            image,truth=read_sample(base,r)
            assert r['split']=='validation'
            raw=predict(image)
            if not len(raw['xy']): continue
            x=independent_features(raw)
            pairs,_=match_coordinates(raw['xy'],truth)
            y=np.zeros(len(x));y[pairs[:,0]]=1
            xs.append(x);ys.append(y);sw.append(np.ones(len(x))/len(x))
        mat=np.vstack(xs); y=np.concatenate(ys); w=np.concatenate(sw);w/=w.mean()
        assert len(y)==model['columns'] and int(y.sum())==model['matched']
        gradients={}
        for name,m in params.items():
            p,z=reconstruct(mat,m)
            e=(p-y)*w
            zmean=w@z/w.sum()
            assert np.max(abs(zmean))<1.e-10
            grad=np.r_[z.T@e+np.array(m['coefficients'])/.05,e.sum()]/w.sum()
            gradients[name]=float(np.max(abs(grad)))
            assert gradients[name]<1.e-5
        result.update(training_columns=len(y),max_weighted_gradient=gradients)
        print('independent training feature and first derivative checks',gradients,flush=True)
    errors={k:0. for k in ('stability','confidence',*params)}
    col_edges=np.r_[0,np.bincount(cols['image_index'],minlength=len(images)).cumsum()]
    for idx in range(len(images)-1,-1,-1):
        row=images[idx]
        ref=lookup[row['image_id']]
        assert ref['group_id'] not in model['groups']
        image,truth=read_sample(base,ref)
        raw=predict(image)
        xy=raw['xy']
        sl=slice(*col_edges[idx:idx+2])
        assert np.array_equal(xy,cols['xy'][sl])
        assert np.array_equal(raw['confidence'],cols['confidence'][sl])
        assert raw['image_confidence']==float(row['s_confidence'])
        pairs,dx=match_coordinates(xy,truth)
        assert np.array_equal(pairs[:,0],np.flatnonzero(cols['matched'][sl]))
        assert np.array_equal(pairs[:,1],cols['ref_index'][sl][pairs[:,0]])
        assert np.array_equal(dx,cols['error_px'][sl][pairs[:,0]])
        assert len(pairs)==int(row['tp']) and len(truth)-len(pairs)==int(row['fn'])
        assert len(xy)-len(pairs)==int(row['fp'])
        x=independent_features(raw)
        for k,m in params.items():
            p,_=reconstruct(x,m)
            s=p.mean() if len(p) else 0
            errors[k]=max(errors[k],float(abs(p-cols[k][sl]).max(initial=0)),float(abs(s-float(row['s_'+k]))))
        seed=int(hashlib.sha256(('118/stability/v1/'+ref['image_id']).encode()).hexdigest()[:16],16)
        state=np.random.Generator(np.random.PCG64(seed))
        lo,hi=np.percentile(image,[1,99])
        perturb=[image+state.normal(scale=(hi-lo)*s,size=image.shape) for s in [.02]*4+[.04]*4]
        keep=np.zeros(len(xy)); dice=[]
        for alt in reversed(perturb):
            points=predict(alt)['xy']
            ij,_=match_coordinates(xy,points)
            keep[ij[:,0]]+=.125
            dice.append(2*len(ij)/(len(points)+len(xy)) if len(points)+len(xy) else 1.)
        assert np.array_equal(keep,cols['stability'][sl])
        s=float(np.mean(dice)) if len(xy) else 0.
        errors['stability']=max(errors['stability'],abs(s-float(row['s_stability'])))
        if idx%100==0:print('views left',idx,'max abs',errors,flush=True)
    assert max(errors.values())<2.e-12
    result.update(stage=stage,images=len(images),columns=int(col_edges[-1]),
                  identical_coordinates=True,identical_assignment=True,
                  image_order='reverse',perturbation_order='reverse',max_abs_score_difference=errors,
                  elapsed_s=time.perf_counter()-started)
    Path(dest).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('data',type=Path)
    a.add_argument('results',type=Path)
    a.add_argument('output',type=Path)
    a.add_argument('--stage',default='pilot')
    a.add_argument('--with-fit',action='store_true')
    opt=a.parse_args()
    audit(opt.data,opt.results,opt.output,opt.stage,opt.with_fit)
