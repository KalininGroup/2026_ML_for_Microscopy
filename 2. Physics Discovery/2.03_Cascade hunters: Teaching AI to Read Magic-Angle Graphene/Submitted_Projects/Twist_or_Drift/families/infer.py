"""Compute out-of-family logits and paired full-network diagnostics with fixed seeds."""
from common import *
from training import restore,get_device,normalize,torch
import argparse


def verify(a,field,arm,fold,allowed,seed,tag):
    path=stem(a.nets,fold,field,arm,seed) if fold>=0 else a.complete/('fov%d_%s_%d'%(field,arm,seed))
    info=json.loads(path.with_suffix('.json').read_text())
    assert info['fov']==field and info['arm']==arm and info['seed']==seed
    assert len(info['epochs'])==36 and info['n_train']==len(allowed)*TRAIN_N
    if fold>=0:
        assert info['fold']==fold and info['keep']==allowed.tolist()==tag['retained']
        assert info['source']==tag['sha256'] and info['n_train']==tag['total']
    return path,info


def field_inputs(a,field,names,group):
    X=[];hdr=[];hashes=[];idx=[];test=[]
    design=json.loads((a.maps/'design.json').read_text())
    assert np.array_equal(design['families'],names)
    prior=Library().labels()
    for prev in (False,True):
        for rep in range(4):
            path=(a.root/'test' if prev else a.maps)/('fov%d/r%03d.npy'%(field,rep))
            data=np.load(path,mmap_mode='r',allow_pickle=False)
            m=json.loads(path.with_suffix('.json').read_text())
            assert digest(path.read_bytes())==m['sha256']
            assert m['rep']==rep and m['fov']==field and m['seed']==(964363 if prev else FRESH)
            hashes.append(m['sha256'])
            if prev:test.append((len(hdr),len(data),rep))
            for (k,condition,mode),extent in zip(m['jobs'],m['extent'],strict=True):
                fold=int(group[k]) if prev else int(design['folds'][k])
                true=prior[k].tolist() if prev else design['labels'][k]
                assert np.array_equal(true[1:],names[fold])
                idx.append(fold)
                hdr.append(dict(fov=field,rep=rep,parent=k,fold=fold,
                            catalogue='original' if prev else 'interlaced',condition=condition,mode=mode,
                            earlier='original' if prev else design['earlier'][k],truth=true,clipped=int(extent[0])))
            X.append(data)
    assert len(hdr)==3768 and len(hashes)==8
    return np.concatenate(X),hdr,np.asarray(idx),test,digest(''.join(hashes).encode())


def run(a,field):
    names,group=fold_masks(Library().labels())
    source=json.loads(a.check.read_text())[str(field)]
    assert source['intersection']==0
    proofs={(row['arm'],row['fold']):row for row in source['blocks']}
    X,headers,ids,check,signature=field_inputs(a,field,names,group)
    device=get_device(a.device)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    output=a.out/('fov%d'%field)
    output.mkdir(exist_ok=True,parents=True)
    save(output/'rows.json',dict(headers=headers,signature=signature))
    completed=0
    for fold in [*range(15),-1]:
        subset=np.flatnonzero(ids==fold) if fold>=0 else np.arange(len(X))
        allowed=np.flatnonzero(group!=fold)
        for arm in ACTUAL:
            if a.partial and fold>=0 and not all(stem(a.nets,fold,field,arm,seed).with_suffix('.json').exists() for seed in SEEDS):
                continue
            batch=[verify(a,field,arm,fold,allowed,seed,proofs.get((arm,fold))) for seed in SEEDS]
            digest_models=np.array([i['model_sha256'] for p,i in batch])
            tag='fold%02d'%fold if fold>=0 else 'complete'
            loc=output/(tag+'_'+arm+'.npz')
            if loc.is_file():
                with np.load(loc,allow_pickle=False) as rec:
                    assert str(rec['signature'])==signature and np.array_equal(rec['weights'],digest_models)
                    assert np.array_equal(rec['subset'],subset) and np.array_equal(rec['allowed'],allowed)
                completed+=1
                continue
            nets=[restore(path,device,info) for path,info in batch]
            rows=[]
            with torch.inference_mode():
                for j in range(0,len(subset),96):
                    inp=normalize(torch.from_numpy(X[subset[j:j+96]]).to(device))
                    rows.append(torch.stack([n(inp) for n in nets]).cpu().numpy())
            raw=np.concatenate(rows,axis=1)
            assert raw.shape==(4,len(subset),86) and np.isfinite(raw).all()
            err=0.
            if fold==-1:
                for start,count,rep in check:
                    with np.load(a.prediction/'test'/('fov%d/r%03d_%s.npz'%(field,rep,arm)),allow_pickle=False) as z:
                        orig=z['logits']
                    d=raw[:,start:start+count]
                    err=max(err,float(abs(orig-d).max()))
                    assert np.array_equal(d.mean(0).argmax(1),orig.mean(0).argmax(1))
                assert err<2.e-4
            savepath=loc.with_suffix('.partial')
            with savepath.open('wb') as fh:
                np.savez(fh,signature=signature,weights=digest_models,subset=subset,allowed=allowed,
                         logits=raw[:,:,allowed],replay_max_difference=err)
            savepath.replace(loc)
            print(field,tag,arm,len(subset),'replay',err,flush=True)
            del nets
            completed+=1
    print('field',field,'models',completed*4,flush=True)
    assert a.partial or completed==32


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('maps','root','nets','complete','out','prediction','check'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='0')
    p.add_argument('--partial',action='store_true',help='Only completed folds. The statistical analysis always requires all folds.')
    a=p.parse_args()
    for f in (0,3):run(a,f)
