"""One record per eligible query and method. Fold and ranking units are separate."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import numpy as np
from archive import get,save,write_table,measurements,here,cells
from predict import grouped,matrix
import csv

def diagnostic():
    with (cells/'results/cells.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    out=[]
    for tag in ['unet','starter']:
        for read,label in [('raw','raw_ok'),('smooth','exact')]:
            for im in sorted(set(r['image'] for r in rows)):
                rs=[r for r in rows if r['tag']==tag and r['image']==im and int(r[label])]
                if not rs:continue
                e=np.array([[float(r[read+'_'+k])-float(r['ref_'+k]) for k in 'xy'] for r in rs])
                mu=e.mean(0)
                offset=mu@mu
                residual=np.mean(np.sum((e-mu)**2,axis=1))
                mse=np.mean(np.sum(e**2,axis=1))
                assert np.isclose(offset+residual,mse)
                out.append(dict(detector=tag,read=read,image=im,n=len(e),bias_x=mu[0],bias_y=mu[1],
                                rms=np.sqrt(mse),residual_rms=np.sqrt(residual),fraction=offset/mse))
    return out

def assess(y,good,pred,groups,fields,centres,exact):
    a,b=pred.T
    keep=np.zeros(len(y),bool)
    for f in np.unique(fields):
        ix=np.flatnonzero(fields==f)
        keep[ix[np.lexsort((centres[ix],a[ix]))[:(len(ix)+1)//2]]]=True
    q=y-b
    m=dict(mae=np.abs(y-a),coverage=(y<=b),radius=b,pinball=np.maximum(.9*q,-.1*q),
           too_low=(y>a),selected=keep,usable=good)
    stats={}
    for g in np.unique(groups):
        k=groups==g
        r={u:float(np.mean(z[k])) for u,z in m.items()}
        r['yield50']=float(np.mean(good[k&keep]))
        r['mae_exact']=float(np.mean(m['mae'][k&exact])) if np.any(k&exact) else None
        r['cov_exact']=float(np.mean(m['coverage'][k&exact])) if np.any(k&exact) else None
        stats[str(g)]=r
    avg={}
    for key in r:
        v=[entry[key] for entry in stats.values() if entry[key] is not None]
        avg[key]=float(np.mean(v)) if v else None
    return dict(macro=avg,groups=stats),keep

def sample(rr):
    y=np.array([float(r['smooth_err']) for r in rr])
    g,f=np.array([[r['group'],r['image']] for r in rr]).T
    ids=np.array([int(r['center']) for r in rr])
    exact=np.array([int(r['exact'])==1 for r in rr])
    return y,exact&(y<=10),g,f,ids,exact

def run(tag,out):
    rr,F,z=measurements(tag)
    X=F
    from archive import indexed
    from features import local,displacement,norm
    refits={}
    for name,g,scale,img,A,B,p in indexed(tag):
        delta=local(img,B[:,:2],scale)[0]
        refits[name]=(delta,p['filtered'])
    changes=[]
    for j,r in enumerate(rr):
        coef,I=refits[r['image']]
        correction=displacement(coef[I[int(r['center'])]][None])[0]
        assert abs(norm(correction)-F['centroid_change'][j])<1e-8
        diff=np.array([float(r['smooth_'+k])-float(r['ref_'+k]) for k in 'xy'])
        changes.append(norm(diff+correction))
    y,ok,g,names,centres,exact=sample(rr)
    results={'refit':{str(k):dict(centroid=float(np.median(np.array(changes)[g==k])),
                        detector=float(np.median(y[g==k]))) for k in np.unique(g)}}
    records=[]
    for split in ['all','fine']:
        subset=np.array([True if split=='all' else r['image']!='sm_7_0' for r in rr])
        rows=[r for r,keep in zip(rr,subset) if keep]
        y,ok,g,names,centres,exact=sample(rows)
        x={k:v[subset] for k,v in X.items()}
        methods={}
        for mode in ['amplitude','centroid','constant','scale','motion','confidence','readout','unsigned','shuffle','randomized','full','quantile']:
            M=matrix(x,mode,names)
            if mode in ('amplitude','centroid'):
                from predict import bare
                pred,k=bare(M[:,0],y,g)
            elif mode=='quantile':
                from predict import direct
                pred=direct(M,y,g)
                k={}
            else:
                pred,k=grouped(M,y,g)
            stats,keep=assess(y,ok,pred,g,names,centres,exact)
            methods[mode]=dict(**stats,factors=k)
            if split=='all':
                for i,r in enumerate(rows):
                    item=dict(image=r['image'],cell=r['cell'],center=r['center'],group=r['group'],method=mode,
                              estimate=pred[i,0],upper=pred[i,1],error=y[i],exact=int(exact[i]),
                              usable=int(ok[i]),keep=int(keep[i]))
                    records.append(item)
        fixed={}
        for k in ['confidence','centermove','symmetry','combined','drift','gap_both','motion']:
            rank=np.array([int(r['rank_'+k]) for r in rows])
            sel=np.zeros(len(y),bool)
            for f in np.unique(names):
                ix=np.flatnonzero(names==f)
                sel[ix]=rank[ix]<=(len(ix)+1)//2
            fixed[k]=float(np.mean([ok[sel&(g==j)].mean() for j in np.unique(g)]))
        results[split]=dict(methods=methods,controls=fixed,n=len(rows),available=int(ok.sum()),n_exact=int(exact.sum()))
    save(out/(tag+'.json'),results)
    write_table(out/(tag+'.csv'),records)

if __name__=='__main__':
    from verify import check
    check()
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    write_table(out/'offset.csv',diagnostic())
    for tag in ['unet','starter']:
        run(tag,out)
        print(tag,'done',flush=True)
