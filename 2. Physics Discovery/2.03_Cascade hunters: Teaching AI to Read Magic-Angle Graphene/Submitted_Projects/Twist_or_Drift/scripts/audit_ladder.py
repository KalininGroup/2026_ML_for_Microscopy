"""Recompute the ladder endpoints by literally resampling all maps in a family.

Preserve repeated copies. The primary detection AUC and every coverage interval
are checked against the fast weighted implementation. Report all combinations
of scope to make the distinction between mismatch-only and all maps explicit.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

def auc(y,x):
    n=y.sum()
    if not 0<n<len(x):return np.nan
    return (rankdata(x)[y].mean()-(n+1)*.5)/(len(x)-n)

def ci(z):return np.nanquantile(z,[.025,.975]).tolist()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dir',default='results/ladder',type=Path)
    parser.add_argument('--fov',type=int,default=0)
    a=parser.parse_args()
    root=a.dir
    summary=json.loads((root/f'analysis_confirm_fov{a.fov}.json').read_text())
    parts=sorted(root.glob(f'confirm_fov{a.fov}_part*.json'))
    G=[r for p in parts for r in json.loads(p.read_text())['records'] if r['kind']=='grid']
    assert len(G)==summary['n_grid_maps'] and len({r['template'] for r in G})==86
    floor=summary['loco_floor'][0]
    theta=np.array([r['truth'][0] for r in G])
    err=np.abs(theta-np.array([r['est'][0] for r in G]))
    base=np.abs(theta-np.array([r['baseline'][0] for r in G]))
    sd=np.array([r['sd_boot'][0] for r in G])
    gap=np.array([r['gap'] for r in G])
    fail=(err>.03);reference=(base>.03)
    coverage=err<=2*np.hypot(sd,floor)
    arm=np.array([f"{r['family']}|{r['dose']}|{r['noise']}" for r in G])
    fam=np.array([f"{r['truth'][1]}_{r['truth'][2]}" for r in G])
    families=np.unique(fam)
    assert len(families)==15
    members=[np.flatnonzero(fam==k) for k in families]
    rng=np.random.default_rng(1)
    nboot=5000
    def indices():
        for _ in range(nboot):
            yield np.concatenate([members[j] for j in rng.choice(len(members),len(members))])
    tested=0
    for k,data in summary['arms'].items():
        ids=arm==k
        assert data['n']==int(ids.sum())
        np.testing.assert_allclose(data['cover2s'],coverage[ids].mean(),atol=1.e-14)
        # Within each arm compress the family list to its eligible rows,
        # without altering its order or removing duplicated rows.
        groups=[m[ids[m]] for m in members]
        v=[]
        for _ in range(nboot):
            ij=np.concatenate([groups[j] for j in rng.choice(len(groups),len(groups))])
            v.append(coverage[ij].mean() if len(ij) else np.nan)
        np.testing.assert_allclose(ci(v),data['cover2s_ci'],atol=1.e-14,rtol=0.)
        tested+=1
    print('coverage checked',tested,flush=True)
    for k in summary['auc']:rng.choice(len(families),(nboot,len(families)))
    def statistic(ix):
        return auc(fail[ix],gap[ix])-auc(fail[ix],sd[ix])
    def metrics(ix):
        return dict(n=len(ix),families=len(set(fam[ix])),templates=len(set(G[i]['template'] for i in ix)),
                    failures=int(fail[ix].sum()),baseline_failures=int(reference[ix].sum()),
                    gain=int((~fail[ix]&reference[ix]).sum()),loss=int((fail[ix]&~reference[ix]).sum()),
                    gap_auc=float(auc(fail[ix],gap[ix])),sd_auc=float(auc(fail[ix],sd[ix])),
                    P1=float(fail[ix].mean()-reference[ix].mean()),P2=float(statistic(ix)))
    mismatch=np.array([r['family']!='in-library' for r in G])
    dev=set(range(0,86,86//12)[:12])
    fresh=np.array([r['template'] not in dev for r in G])
    out={}
    for label,flag in [('all',np.ones(len(G),bool)),('mismatch',mismatch),('new',fresh),('new_mismatch',fresh&mismatch)]:
        row=metrics(np.flatnonzero(flag))
        vals=[]
        for ids in indices():
            ix=ids[flag[ids]]
            vals.append((fail[ix].mean()-reference[ix].mean(),statistic(ix)))
        row.update(P1_ci95=ci(np.array(vals)[:,0]),P2_ci95=ci(np.array(vals)[:,1]))
        if label=='all':
            np.testing.assert_allclose(row['P2_ci95'],summary['primary']['ci95'],rtol=0,atol=1.e-12)
            np.testing.assert_allclose(row['P2'],summary['primary']['value'],rtol=0,atol=1.e-12)
        out[label]=row
        print(label,row['n'],row['P1'],row['P1_ci95'],row['P2'],row['P2_ci95'],flush=True)
    info=dict(fov=a.fov,n_boot=nboot,seed=1,arms_checked=tested,dev_template_indices=sorted(dev),scopes=out)
    (root/f'audit_fov{a.fov}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
