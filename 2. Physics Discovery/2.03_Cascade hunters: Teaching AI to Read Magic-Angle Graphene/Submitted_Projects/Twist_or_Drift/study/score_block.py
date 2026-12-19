"""Combine independent survey and zoom profiles into change scores.

Consumes no generation labels until all ordinary predictions are finished. An
optional oracle deletion stress uses the *same* removed pair under both H0/H1.
"""
import numpy as np
from pathlib import Path
import sys,time,json,argparse,hashlib
from scipy.special import logsumexp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.library import Library
from decision import paired_scores,edges
from controls import controls
from generate_profiles import write,array_hash

def marginal(s,t,parent,P):
    """Temperature-scaled model averages. Gate weights are uniform.
    Source template is uniform. Given a change, choose uniformly among its neighbours.
    """
    i,j=edges(P)
    log_degree=np.log(np.bincount(i,minlength=len(P)))
    S=np.log(np.maximum(s.astype(float),1.e-8))
    # Bound memory and preserve the same summation order for every observation.
    ans={}
    for beta in (4.,16.,64.):
        a=logsumexp(-beta*S,axis=2)
        b=np.concatenate([logsumexp(-beta*np.log(np.maximum(t[r:r+64].astype(float),1.e-8)),axis=2) for r in range(0,len(t),64)])
        g=a[parent]
        alt=logsumexp(g[:,i]+b[:,j]-log_degree[i],axis=1)
        null=logsumexp(g+b,axis=1)
        ans['marginal%d'%beta]=(alt-null)/beta
    return ans

def ordinary(lib,s,t,parent,X,Y,kind,full=True):
    P=lib.labels()
    pred=paired_scores(s,t,parent,P)
    if full:
        pred.update(marginal(s,t,parent,P))
        pred.update(controls(X,Y,parent,lib,kind))
    assert all(len(v)==len(Y) and np.isfinite(v).all() for v in pred.values())
    return pred

def removed_mask(P,held):
    """Every remaining source must have a neighbour for a locked-transmission comparison."""
    i,j=edges(P)
    avail=np.ones((len(held),len(P)),bool)
    for k,group in enumerate(held):
        avail[k,group]=False
        valid=avail[k,i]&avail[k,j]
        avail[k]&=np.bincount(i[valid],minlength=len(P))>0
    return avail

def block(lib,d,a):
    start=time.perf_counter()
    meta=json.loads((d/'done.json').read_text())
    kind=meta['config']['kind']
    if (d/a.name).is_file() and not a.force:return
    X,Y=[np.load(d/(r+'.npy'),allow_pickle=False) for r in ('survey','target')]
    s,t=[np.load(d/(r+'_profile.npy'),allow_pickle=False) for r in ('source','target')]
    for z,item,role in [(X,s,'source'),(Y,t,'target')]:
        assert array_hash(z)==meta[role+'_sha256'] and array_hash(item)==meta[role]['loss_sha256']
    parent=np.repeat(np.arange(len(X)),8)
    pred=ordinary(lib,s,t,parent,X,Y,kind,not a.short)
    # Evaluation and the explicitly labelled *removed-candidate* stress begin here.
    labels=json.loads((d/'label.json').read_text())
    assert len(labels)==len(Y) and np.array_equal(parent,[r['block'] for r in labels])
    assert np.array_equal(np.tile([0,1],len(Y)//2),[r['change'] for r in labels])
    if a.remove:
        held=np.array([[r['source'],r['target']] for r in labels[1::8]])
        assert np.all(held[:,0]!=held[:,1]) and all((held[r['block'],r['change']]==r['target']) for r in labels)
        ok=removed_mask(lib.labels(),held)
        stress=paired_scores(s,t,parent,lib.labels(),allow=ok)
        pred.update({'deleted_'+k:v for k,v in stress.items() if k in ('free','locked','shared','nominal','source_loss','target_loss')})
    path=d/a.name
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as dst:np.savez_compressed(dst,**pred)
    tmp.replace(path)
    print(d,len(pred),len(Y),round(time.perf_counter()-start,2),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--short',action='store_true',help='Only profile scores')
    parser.add_argument('--remove',action='store_true',help='Also remove both possible truths for each survey')
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--name',default='decisions.npz')
    a=parser.parse_args()
    lib=Library()
    for path in a.paths:
        if path.is_file():continue
        for p in sorted(path.glob('r*/done.json')):block(lib,p.parent,a)
if __name__=='__main__':main()
