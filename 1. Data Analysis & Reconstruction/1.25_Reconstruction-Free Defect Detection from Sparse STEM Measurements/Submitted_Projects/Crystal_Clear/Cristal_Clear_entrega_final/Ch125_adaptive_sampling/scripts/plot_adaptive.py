"""Figure and tables for the adaptive-sampling extension.
Usage: python plot_adaptive.py [results_adaptive]
F1 pools TP/FP/FN over all test images and seeds. 95 % intervals: bootstrap over
whole images (seeds of one image stay together), because images are the independent units.
Gains are paired: both strategies are resampled with the same images.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ORDER=['Random','Block','FFT-targeted','Adaptive']
COLOR=dict(zip(ORDER,['#257de0','#f47230','#00b894','#f2a600']))
INK,MUTED='#191919','#666666'
PAIRS=[('Adaptive','Random'),('FFT-targeted','Random'),('Adaptive','FFT-targeted')]

def main(folder='results_adaptive',B=10000):
    out=Path(folder); d=pd.read_csv(out/'adaptive_results.csv',dtype={'image_id':str})
    ids=d.image_id.unique(); ks=sorted(d.k.unique()); n=len(ids); ns=d.seed.nunique()
    assert len(d)==n*ns*len(ks)*len(ORDER),'incomplete run'
    pick=np.random.default_rng(0).integers(0,n,(B,n))
    f1=lambda c:2*c[...,0]/(2*c[...,0]+c[...,1]+c[...,2])
    est,boot={},{}; rows=[]; gains=[]
    for k in ks:
        pct=d[d.k==k].measured_pct.mean()
        for s in ORDER:
            g=d[(d.k==k)&(d.strategy==s)]; c=g.groupby('image_id')[['tp','fp','fn']].sum().reindex(ids).to_numpy(float)
            est[k,s]=f1(c.sum(0)); boot[k,s]=f1(c[pick].sum(1)); lo,hi=np.percentile(boot[k,s],[2.5,97.5]); t=c.sum(0)
            rows.append(dict(strategy=s,k=k,measured_pct=pct,precision=t[0]/(t[0]+t[1]),recall=t[0]/(t[0]+t[2]),f1=est[k,s],f1_lo=lo,f1_hi=hi,n_images=n,n_seeds=ns))
        for a,b in PAIRS:
            lo,hi=np.percentile(boot[k,a]-boot[k,b],[2.5,97.5])
            F=lambda s:(lambda c:f1(c.to_numpy(float)))(d[(d.k==k)&(d.strategy==s)].groupby('image_id')[['tp','fp','fn']].sum().reindex(ids))
            gains.append(dict(comparison=f'{a} - {b}',k=k,measured_pct=pct,f1_gain=est[k,a]-est[k,b],lo=lo,hi=hi,clear_of_0=bool(lo>0 or hi<0),images_better=int((F(a)>F(b)).sum()),n_images=n))
    M,G=pd.DataFrame(rows),pd.DataFrame(gains); M.to_csv(out/'adaptive_metrics.csv',index=False); G.to_csv(out/'adaptive_paired_gain.csv',index=False)
    plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans','text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':MUTED})
    fig,ax=plt.subplots(1,2,figsize=(13.3,5.6),gridspec_kw=dict(width_ratios=[1.75,1],wspace=.2)); x=np.arange(len(ks)); w=.2
    lab=[f'{d[d.k==k].measured_pct.mean():.1f} %' for k in ks]
    for j,s in enumerate(ORDER):
        g=M[M.strategy==s]; p=x+(j-1.5)*w
        ax[0].bar(p,g.f1,w*.9,color=COLOR[s],label=s)
        ax[0].errorbar(p,g.f1,yerr=[g.f1-g.f1_lo,g.f1_hi-g.f1],fmt='none',ecolor=INK,elinewidth=1.3,capsize=3)
        for q,v,h in zip(p,g.f1,g.f1_hi): ax[0].text(q,h+.012,f'{v:.2f}',ha='center',fontsize=10.5)
    ax[0].set_ylim(0,1); ax[0].set_ylabel('F1'); ax[0].set_title('Defect detection F1',loc='left',fontweight='bold'); ax[0].legend(frameon=False,loc='upper left',ncol=2,fontsize=11)
    for (a,b),c,mk,dx,txt in [(PAIRS[0],INK,'o',-.07,'Adaptive − Random'),(PAIRS[2],MUTED,'s',.07,'Adaptive − FFT-targeted')]:
        g=G[G.comparison==f'{a} - {b}']; ax[1].errorbar(x+dx,g.f1_gain,yerr=[g.f1_gain-g.lo,g.hi-g.f1_gain],fmt=mk,ms=6,color=c,capsize=4,elinewidth=1.6,label=txt)
        for q,v,h in zip(x+dx,g.f1_gain,g.hi): ax[1].text(q,h+.008,f'{v:+.3f}',ha='center',fontsize=10.5)
    ax[1].axhline(0,color=INK,lw=1); ax[1].set_ylim(-.05,.4); ax[1].set_xlim(-.6,len(ks)-.4); ax[1].set_ylabel('Gain in F1'); ax[1].set_title('Paired gain of adaptive sampling',loc='left',fontweight='bold'); ax[1].legend(frameon=False,loc='upper left',fontsize=11)
    for a in ax:
        a.set_xticks(x,lab); a.set_xlabel('Pixels measured'); a.spines[['top','right']].set_visible(False); a.spines[['left','bottom']].set_color('#bbbbbb'); a.grid(axis='y',color='#e6e6e6',lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
    det=json.loads((out/'run.json').read_text()).get('detector','rule-based score, same fixed threshold for every strategy') if (out/'run.json').exists() else 'rule-based score, same fixed threshold for every strategy'
    fig.text(.5,-.07,f'{n} held-out WSe$_2$ test images, {ns} seeds, equal pixel count for every strategy. Error bars: 95 % bootstrap intervals over images.\nDetector: {det}.',ha='center',fontsize=10.5,color=MUTED)
    for e in ('png','pdf'): fig.savefig(out/f'adaptive_f1_figure.{e}',dpi=200,bbox_inches='tight',facecolor='white')
    print(M.round(3).to_string(index=False)); print(); print(G.round(4).to_string(index=False))
if __name__=='__main__': main(*sys.argv[1:2])
