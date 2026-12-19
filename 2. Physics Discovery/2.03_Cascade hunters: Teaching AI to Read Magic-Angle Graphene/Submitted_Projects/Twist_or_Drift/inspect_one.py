"""One reproducible development example. This script can only open the public development split."""
from pathlib import Path
import os,json,argparse,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(k,'1')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from chid.fit import Fitter
from chid.posterior import library,log_post,near_matrix,decide,sigmas
from cascade_hunters.baseline import Baseline,prep,EMAX,DV,STEP
import cascade_hunters as ch

def inspect(pid):
    if pid not in ch.pseudo_ids('dev'):raise ValueError('Choose an ID from the public development split.')
    item=ch.load_pseudo(pid,'dev')
    v,g,z=(item[k] for k in ('bias','gate','didv'))
    base=Baseline()
    official=base.predict(z,g)
    B=base.cand[official['cascade']]
    j=np.clip(np.round((g/DV+4)/STEP).astype(int),0,len(base.nu_fine)-1)
    baseline=B[:,j]
    model=Fitter(item['meta']['level'])
    r=model.run(z,v,g)
    names,P=library()
    lp=log_post(r['chi2'],names,r['npix'])
    pred,_,p=decide(lp,P,*near_matrix(P),'near')
    error=sigmas(pred,p,P)
    name=names[np.argmax(p)]
    regime=min(r['chi2'][name],key=r['chi2'][name].get)
    cfg=r['cfg'][name][regime]
    material=P[names.index(name)]
    nominal=dict(cfg,gate=(0.,DV,0.))
    def render(q):
        return prep(model.render_cfg(name,q,v,g)*r['B'][:,None],base.bias)
    observed=prep(z,base.bias)
    images=[observed,baseline,render(nominal),render(cfg)]
    correlations=[float(np.corrcoef(observed.ravel(),a.ravel())[0,1]) for a in images[1:]]
    assert abs(correlations[0]-official['score'])<1e-6
    cols=['theta','eps','w0w1']
    scores=dict(id=pid,level=item['meta']['level'],baseline=[float(official[q]) for q in cols],
                estimate=pred.tolist(),reported_scales=np.asarray(error).tolist(),illustrated_material=material.tolist(),
                regime=regime,correlations=correlations,fitted_gate=list(cfg['gate']))
    # Only now read the public answer to this individual problem.
    label=ch.dev_answers()[pid]
    scores['truth']=[float(label[k]) for k in cols]
    scores['exact']=bool(np.allclose(scores['truth'],pred,rtol=0.,atol=1.e-10))
    return scores,images,base.bias[np.abs(base.bias)<=EMAX],g

def figure(info,images,bias,gate):
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    colors=['#081b30','#453c79','#a44477','#f2715a','#ffe8a5']
    palette=LinearSegmentedColormap.from_list('spectrum',colors)
    fig,ax=plt.subplots(1,4,figsize=(13,3.8),sharey=True,layout='constrained')
    lo,hi=np.quantile(images[0],[.01,.99])
    for i,(axis,title,a) in enumerate(zip(ax,['Observation','Correlation baseline','Fitted, nominal gate','Fitted, adjusted gate'],images)):
        axis.pcolormesh(bias,gate,a.T,cmap=palette,vmin=lo,vmax=hi,shading='nearest',rasterized=True)
        suffix='' if not i else '   r = %.3f'%info['correlations'][i-1]
        axis.set_title(title+suffix,fontsize=10,fontweight='bold',loc='left')
        axis.set_xlabel('Bias (mV)')
    ax[0].set_ylabel('Gate (V)')
    fig.suptitle('Development example   /   '+info['id']+'   /   '+info['level'],fontsize=13,fontweight='bold',x=.02,ha='left')
    return fig

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--id',default='pe_0896')
    p.add_argument('--out',type=Path,required=True,help='A new output directory')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    obs=inspect(a.id)
    data=json.dumps(obs[0],indent=2,allow_nan=False)
    (a.out/'example.json').write_text(data+'\n')
    print(data)
    figure(*obs).savefig(a.out/'fit.png',dpi=150)
