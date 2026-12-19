"""Exploratory paired-temperature transfer after the primary forecast in response.py."""
from response import (PARAMS, hashfile, source, render, observed, rmse, write, blocked, rank,
                      theory_index, json, np, Path, argparse, csv)

MEASURED={6.:5.76,11.6:11.46}


def load(folder,row,T):
    p=json.loads((folder/'finished.json').read_text())
    cpu=json.loads((folder/'cpu_check.json').read_text())
    assert cpu['states']==p['retained'] and cpu['max_cpu_difference']<5e-9
    assert all(abs(p[k]-row[k])<1e-8 for k in PARAMS) and abs(p['T']-T)<1e-8
    thf=json.loads((folder/'params.json').read_text())['thf']
    with (folder/'convergence.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==41
    ok=np.array([r['converged']=='True' for r in rows])
    assert sum(ok)==cpu['states']
    nu,mu,nf=[np.array([float(r[k]) if v else np.nan for r,v in zip(rows,ok)]) for k in ('solver_nu','mu_meV','nf')]
    # Use the nominal target to screen rows even if a solver lands near an entirely different grid cell.
    keep=ok&(np.abs(nu-np.arange(41)/10.)<.0002)
    d=source(row['name'],[row[k] for k in PARAMS],thf,nu,mu,nf,keep)
    d['rejected']=int((ok&~keep).sum())
    return d


def read_all(root):
    pairs={}
    for row in sorted(theory_index(),key=lambda z:z['name']):
        slug='th%03d_e%02d_r%d_T'%(round(row['theta']*100),int(row['eps']),round(row['w0w1']*10))
        pairs[row['name']]=[load(root/(slug+'%03d'%round(T*10)),row,T) for T in MEASURED]
    assert len(pairs)==86
    return pairs


def compare(mats,measure,shared):
    info,curves,screen=[],[],[]
    for name,pair in mats.items():
        union=np.intersect1d(*[x['at'] for x in pair]) if shared else None
        meta,values=zip(*(render(d,union) for d in pair))
        screen.append(dict(name=name,cold=meta[0],warm=meta[1]))
        if all(d['eligible'] for d in meta):
            info.append(meta[0])
            curves.append([x[0] for x in values])
    cold,warm=np.array(curves).transpose(1,0,2)
    y0,y1=[measure[T] for T in MEASURED.values()]
    dY=warm-cold
    dy=y1-y0
    tests={'cold_on_cold':(cold,y0),'warm_on_cold':(warm,y0),
           'warm_on_warm':(warm,y1),'cold_on_warm':(cold,y1),
           'difference':(dY,dy),'swapped':(-dY,dy)}
    scores={name:rank(info,z,y) for name,(z,y) in tests.items()}
    zero=float(rmse(dy))
    transfers={}
    for name,src,dst,ys,yt in (('cold_to_warm',cold,warm,y0,y1),('warm_to_cold',warm,cold,y1,y0)):
        i=int(np.argmin(rmse(src-ys)))
        delta=dst[i]-src[i]
        obs=yt-ys
        transfers[name]=dict(name=info[i]['name'],zero=zero,matched=float(rmse(obs-delta)),
                             swapped=float(rmse(obs+delta)),absolute_on_target=float(rmse(yt-dst[i])),
                             absolute_reuse_source=float(rmse(yt-src[i])))
    return dict(n=len(info),zero=zero,fit=scores,transfer=transfers,blocked_difference=blocked(info,dY,dy)),screen


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    pairs=read_all(a.root)
    y,sha=observed()
    for shared,tag in [(False,'eligible'),(True,'shared_rows')]:
        study,screen=compare(pairs,y,shared)
        write(a.out/(tag+'.json'),dict(source_sha256=sha,**study))
        write(a.out/(tag+'_screen.json'),screen)
        print(tag,study['n'],study['transfer'])
