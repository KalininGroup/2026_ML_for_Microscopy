"""Development comparison of direct-registration choices before the withheld midpoint test."""
from pathlib import Path
import numpy as np
import sys,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from analyze_factorial import train_dir
from statistics_pairs import Library,aggregate,auc,summarize_groups
from generate_profiles import write
from registered import run,COLUMNS
OPTIONS={
    'linear':dict(base=.65,blur=(1.1,1.65,2.2),log=False,degree=1),
    'log':dict(base=.65,blur=(1.1,1.65,2.2),log=True,degree=2),
    'smoothed':dict(base=1.5,blur=(1.,1.45,1.95,2.35),log=False,degree=1),
    'smooth_log':dict(base=1.5,blur=(1.,1.45,1.95,2.35),log=True,degree=2)
}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--reps',type=int,default=2)
    parser.add_argument('--fields',nargs='+',default=['bias33','zoom'])
    parser.add_argument('--options',nargs='+',default=list(OPTIONS))
    parser.add_argument('--batch',type=int,default=8)
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    devices=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    lib=Library()
    for field in a.fields:
        d=aggregate(lib.labels(),train_dir(a.root,field),a.reps)
        y=d['y'];g=d['group']
        for opt in a.options:
            target=a.out/(field+'_'+opt)
            target.mkdir(exist_ok=True,parents=True)
            data=[];timers=[]
            for rep in range(a.reps):
                tag='r%03d'%rep
                p=train_dir(a.root,field)/tag
                path=target/(tag+'.npz');info=target/(tag+'.json')
                if not(path.exists() and info.exists()):
                    S=np.load(p/'survey.npy',allow_pickle=False)
                    T=np.load(p/'target.npy',allow_pickle=False)
                    parent=np.repeat(np.arange(len(S)),8)
                    scores,stats=run(S,T,parent,field,devices=devices,batch=a.batch,**OPTIONS[opt])
                    np.savez_compressed(path,**scores)
                    write(info,stats)
                with np.load(path,allow_pickle=False) as f:data.append(dict(f))
                timers.append(json.loads(info.read_text()))
            scores={key:np.concatenate([x[key] for x in data]) for key in COLUMNS[:4]}
            scores.update({key:d['raw'][key] for key in ['align','free','deleted_free']})
            summary=dict(field=field,settings=OPTIONS[opt],times=[s['seconds'] for s in timers],n=len(y),methods={})
            for k,v in scores.items():
                cut=float(np.quantile(v[y==0],.95,method='higher'))
                z=summarize_groups(y,v,g)
                summary['methods'][k]=dict(auc=auc(y,v),macro=float(z.mean()),by_family=z.tolist(),
                                           training_cut=cut,tpr=float((v[y==1]>cut).mean()))
            write(target/'summary.json',summary)
            print(field,opt,[round(x,2) for x in summary['times']],{k:round(z['macro'],4) for k,z in summary['methods'].items()},flush=True)
if __name__=='__main__':main()
