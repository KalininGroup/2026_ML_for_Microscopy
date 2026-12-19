"""Exploratory application of direct registration to existing paired and reference maps."""
import sys,argparse,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from registered import run,COLUMNS
from registered_dev import OPTIONS
from transfer import truth,sample,DRIFTS
from acquisition import cut
from analyze_factorial import REPS,train_dir
from statistics_pairs import Library,aggregate,auc,summarize_groups,effect
from generate_profiles import write,array_hash
PICKS={'zoom':'linear','bias33':'log'}
def get(a,field,tag,S,T,parent):
    path=a.out/(tag+'_'+field+'.npz')
    info=path.with_suffix('.json')
    config=dict(field=field,opt=PICKS[field],src=array_hash(S),dst=array_hash(T),links=array_hash(parent))
    if not (path.exists() and info.exists()):
        scores,runinfo=run(S,T,parent,field,devices=a.gpus,batch=a.batch,**OPTIONS[PICKS[field]])
        np.savez_compressed(path,**scores)
        write(info,dict(config=config,run=runinfo))
    assert json.loads(info.read_text())['config']==config
    with np.load(path,allow_pickle=False) as d:return dict(d)

def training(a,lib,field):
    tr=aggregate(lib.labels(),train_dir(a.root,field),2)
    loc=a.dev/(field+'_'+PICKS[field])
    x=[]
    for i in range(2):
        with np.load(loc/('r%03d.npz'%i),allow_pickle=False) as d:x.append(dict(d))
    raw={k:np.concatenate([r[k] for r in x]) for k in COLUMNS[:4]}
    cutoffs=[]
    for i in range(15):
        use=(tr['y']==0)&(tr['group']!=i)
        cutoffs.append({k:float(np.quantile(v[use],.95,method='higher')) for k,v in raw.items()})
    return cutoffs,int(np.flatnonzero(np.isclose(tr['groups'],[6,.8]).all(axis=1))[0])

def within(a,lib,stress):
    for field in PICKS:
        folder=a.root/'confirm'/stress/field
        cutoffs,_=training(a,lib,field)
        rows=[]
        for i in range(REPS[stress]):
            d=folder/('r%03d'%i)
            S=np.load(d/'survey.npy',allow_pickle=False)
            T=np.load(d/'target.npy',allow_pickle=False)
            rows.append(get(a,field,stress+'_%03d'%i,S,T,np.repeat(np.arange(len(S)),8)))
        obs=aggregate(lib.labels(),folder,REPS[stress])
        y=obs['y'];g=obs['group']
        res=dict(n=len(y),opt=PICKS[field],methods={})
        for method in COLUMNS[:4]:
            z=np.concatenate([t[method] for t in rows])
            high=np.array([cutoffs[j][method] for j in g])
            val=dict(macro=float(summarize_groups(y,z,g).mean()),auc=auc(y,z),
                     fpr=float((z[y==0]>high[y==0]).mean()),tpr=float((z[y==1]>high[y==1]).mean()))
            val['contrasts']={k:effect(y,z,obs['raw'][k],g,.95) for k in ['free','align','deleted_free']}
            res['methods'][method]=val
        write(a.out/('result_'+stress+'_'+field+'.json'),res)
        print(stress,field,'n',len(y),'macro',round(res['methods']['matched']['macro'],5),
              'fpr/tpr',*[round(res['methods']['matched'][k],5) for k in ('fpr','tpr')],flush=True)

def external(a,lib,task):
    from transfer import REPEATS
    for mode in ('common','native'):
        materials=truth(task,lib,a.offgrid,mode)
        data={field:[] for field in PICKS}
        records=[]
        batch=24 if task=='null' else 8
        for start in range(0,REPEATS[task],batch):
            stop=start+batch
            tag=task+'_'+mode+'_%03d_%03d'%(start,stop)
            S,T,meta=sample(task,mode,*materials,start,stop)
            prev=json.loads((a.transfer/(tag+'.json')).read_text())
            assert prev['metadata']==meta and prev['survey']['input_sha256']==array_hash(S)
            for field in PICKS:
                B=cut(T,field)
                assert prev['target'][field]['input_sha256']==array_hash(B)
                data[field].append(get(a,field,tag,S,B,np.array([m['block'] for m in meta])))
            records+=meta
        y=np.array([t['change'] for t in records])
        key='survey' if task=='null' else 'pair'
        grp=np.array([t[key] for t in records])
        drift=np.array([t['drift'] for t in records])
        out={}
        for field in PICKS:
            scores={k:np.concatenate([t[k] for t in data[field]]) for k in COLUMNS[:4]}
            cutoffs,group=training(a,lib,field)
            groups={}
            for level in sorted(set(grp))+([] if task=='null' else ['all']):
                mask=grp==level if level!='all' else np.ones(len(grp),bool)
                rates={}
                for d in ['standard']+DRIFTS:
                    use=mask & ((drift!='registration') if d=='standard' else (drift==d))
                    methods={}
                    for k,v in scores.items():
                        limit=cutoffs[group][k]; n=use&(y==0); m=use&(y==1)
                        u=dict(n0=int(n.sum()),n1=int(m.sum()),false_dev=int((v[n]>limit).sum()),fpr_dev=float((v[n]>limit).mean()),cutoff=limit)
                        if m.sum():u.update(tpr_dev=float((v[m]>limit).mean()),auc=auc(y[use],v[use]))
                        methods[k]=u
                    rates[d]=methods
                groups[level]=rates
                r=rates['standard']['matched']
                print(mode,field,level,'fpr_dev',round(r['fpr_dev'],5),'auc',r.get('auc','null'),flush=True)
            out[field]=groups
        write(a.out/('result_'+task+'_'+mode+'.json'),out)

def main():
    parser=argparse.ArgumentParser()
    for key in ('root','dev','out','offgrid','transfer'):
        parser.add_argument('--'+key,type=Path,required=key in ('root','dev','out'))
    parser.add_argument('--tasks',nargs='+',default=list(REPS),choices=list(REPS)+['null','midpoints'])
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--batch',type=int,default=8)
    a=parser.parse_args()
    a.gpus=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    lib=Library()
    for task in a.tasks:
        if task in REPS:within(a,lib,task)
        else:external(a,lib,task)
if __name__=='__main__':main()
