"""Figure 7: Validation ablation (473 formula-grouped held-out images; local Cartesian proxy). Oracle rows use truth."""
import numpy as np,pandas as pd
from style import *
A=pd.read_csv(ROOT.parents[1]/'_facts/validation_ablation.csv')
rows=[('B3 (physical top-1)',A.iloc[0],'model'),('B3+H3',A.iloc[1],'model'),('F2 (element-role reassignment)',A.iloc[2],'model'),
      ('B3+H3+LightGBM 2209\n(final frozen)',A.iloc[3],'final'),('Oracle: best of B3 Top-10',A.iloc[9],'oracle'),('Oracle: extended pool',A.iloc[11],'oracle')]
f,ax=plt.subplots(1,3,figsize=(13,4.2),sharey=True)
names=[r[0] for r in rows];y=np.arange(len(rows))
def style_of(k):return dict(model=dict(color=C['blue']),final=dict(color=C['orange']),oracle=dict(color='white',edgecolor=C['violet'],hatch='///',linewidth=1.2,linestyle='--'))[k]
for a,(col,lab,fmt) in zip(ax,[('mean_rmsd_registered_A','mean Cartesian RMSD over registered (Å)',lambda v,r:f'{v:.3f}  (n={int(r.n_registered)})'),
                              ('pooled_rmsd_A','atom-pooled Cartesian RMSD (Å)',lambda v,r:f'{v:.3f}'),
                              ('strict_hit_rate','strict-hit rate (denominator 473)',lambda v,r:f'{v*100:.1f} % ({int(r.n_strict_hit)})')]):
    for i,(n,r,k) in enumerate(rows):
        v=float(r[col]);a.barh(i,v,height=0.6,**style_of(k));a.annotate(fmt(v,r),(v,i),xytext=(3,0),textcoords='offset points',va='center',fontsize=8)
    a.set_xlabel(lab);a.set_xlim(0,{'mean_rmsd_registered_A':0.75,'pooled_rmsd_A':1.1,'strict_hit_rate':1.0}[col])
ax[0].set_yticks(y,names);ax[0].invert_yaxis()
for a,l in zip(ax,'abc'):panel(a,l)
f.text(0.5,-0.06,'Internal Validation split (473 images, formula-grouped from the official Train data; reused during development, so not an independent test). '
       'Hatched violet = ORACLE that selects with the true structure — a diagnostic upper bound of the candidate space, not a model. Registered sets differ between rows.',ha='center',fontsize=8,color=TXT2,wrap=True)
f.tight_layout()
A.to_csv(ROOT/'ablation_results.csv',index=False)
pd.DataFrame([dict(method=n.replace('\n',' '),kind=k,n_total=int(r.n_total),n_registered=int(r.n_registered),mean_rmsd_registered_A=float(r.mean_rmsd_registered_A),
  pooled_rmsd_A=float(r.pooled_rmsd_A),n_strict_hit=int(r.n_strict_hit),strict_hit_rate=float(r.strict_hit_rate)) for n,r,k in rows]).to_csv(SRC/'Figure_07_ablation.csv',index=False)
save(f,'Figure_07_ablation','Algorithm ablation on the internal Validation split (473 images; local Cartesian Å proxy). Mean RMSD is over each method\'s own registered set '
 '(458, 458, 458, 462, 467, 468). On the 457 images registered by both, LightGBM 2209 lowers the mean Cartesian RMSD of B3+H3 from 0.4358 Å to 0.1861 Å (−57.3 %) and raises strict hits from 200 to 231 of 473. '
 'F2 improves B3+H3 alone (0.4354 → 0.3083 Å) but gives no gain on top of LightGBM (0.18530 vs 0.18527 Å) and is not in the final model. '
 'Oracle rows pick the candidate closest to the truth and are diagnostic upper bounds only.',
 ['_facts/validation_ablation.csv (recomputed from Final_Submission validation_detail.csv / picker_detail.csv / expanded_oracle.csv)','source_data/Figure_07_ablation.csv','03_RESULTS_AND_FIGURES/ablation_results.csv'])
