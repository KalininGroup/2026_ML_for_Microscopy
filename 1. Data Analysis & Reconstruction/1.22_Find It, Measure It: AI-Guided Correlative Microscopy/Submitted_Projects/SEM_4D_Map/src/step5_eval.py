"""Self-evaluation: (1) is the BSD-based confidence calibrated against FIRE? (2) does the BSD-guided plan find soft domains faster than random scans?"""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
Z=np.load('poly_maps.npz'); S=Z['S']; va=Z['va']; cls=Z['cls']; se7=Z['se7']; PX=0.04
soft=(cls==1)|( (cls>=3)&(cls<=4)&(Z['STIFF']<np.nanmedian(Z['STIFF'])) )
truth=ndi.binary_opening(cls==1,iterations=1)&va
Sz=(S-np.median(S))/(1.4826*np.median(np.abs(S-np.median(S)))); Sg=ndi.gaussian_filter(Sz,1.5)
SEz=ndi.gaussian_filter((se7-np.median(se7))/(1.4826*np.median(np.abs(se7-np.median(se7)))),1.0)
shadow=ndi.binary_dilation((ndi.gaussian_filter(Sz,1.0)>3.0)|(np.abs(SEz)>4.5),iterations=8)
# (1) calibration: logistic fit of P(soft | BSD darkness) on even rows of FIRE field, test on odd rows
m=ndi.binary_erosion(va,iterations=5)&~shadow
rows=np.arange(S.shape[0])[:,None]*np.ones((1,S.shape[1]),int)
tr=m&(rows//50%2==0); te=m&(rows//50%2==1)
from sklearn.linear_model import LogisticRegression
# darkness is NOT monotonic with softness (very dark spots are pits/holes), so use a binned lookup table
edges=np.quantile(Sg[tr],np.linspace(0,1,41)); edges[0]-=1e9; edges[-1]+=1e9
bi=lambda v: np.clip(np.digitize(v,edges)-1,0,39)
lut=np.array([truth[tr][bi(Sg[tr])==k].mean() if (bi(Sg[tr])==k).any() else 0 for k in range(40)])
p=lut[bi(Sg[te])]; y=truth[te]
bins=np.linspace(0,1,11); idx=np.digitize(p,bins)-1
cal=[(p[idx==k].mean(),y[idx==k].mean(),int((idx==k).sum())) for k in range(10) if (idx==k).sum()>200]
ece=sum(n*abs(a-b) for a,b,n in cal)/sum(n for *_,n in cal)
calx=[c for c in cal if c[0]>0.1]; ece_hi=sum(n*abs(a-b) for a,b,n in calx)/max(sum(n for *_,n in calx),1)
P_soft=np.where(shadow,np.nan,lut[bi(Sg)])
np.save('poly_bsd_soft_prob.npy',P_soft.astype(np.float32))
# (2) plan efficiency inside FIRE field: hide FIRE, place 2x2 um scans at BSD-ranked candidates vs random
lab,n=ndi.label(truth); sizes=ndi.sum(np.ones_like(lab),lab,range(1,n+1))*PX**2; dia=2*np.sqrt(sizes/np.pi)
MIN_D=float(__import__('os').environ.get('MIN_D','1.0'))
big=[i+1 for i in range(n) if dia[i]>=MIN_D]; cent={i:ndi.center_of_mass(lab==i) for i in big}

half=int(round(1.0/PX))
cand=ndi.binary_opening((Sg<-2.0)&~shadow&m,iterations=2); cl,cn=ndi.label(cand)
cc=[ndi.center_of_mass(cl==i+1) for i in range(cn)]; cs=ndi.sum(np.ones_like(cl),cl,range(1,cn+1))
order=np.argsort(-cs); scans=[cc[i] for i in order]
def found(scans,k):
    got=set()
    for (y,x) in scans[:k]:
        for i,(cy,cx) in cent.items():
            if abs(cy-y)<=half and abs(cx-x)<=half: got.add(i)
    return len(got)/max(len(cent),1)
ys,xs=np.where(m); rng=np.random.default_rng(0)
K=list(range(1,31))
guided=[found(scans,k) for k in K]
rand=np.mean([[found([(ys[j],xs[j]) for j in rng.choice(len(ys),30)],k) for k in K] for _ in range(200)],0)
json.dump(dict(calibration=[dict(pred=round(float(a),3),obs=round(float(b),3),n=c) for a,b,c in cal],ECE=float(ece),ECE_pred_above_0p1=float(ece_hi),
   n_soft_domains_ge_1um=len(cent),guided_recall=dict(zip(map(str,K),map(float,guided))),random_recall=dict(zip(map(str,K),map(float,rand)))),open('eval_summary.json','w'),indent=1)
print('ECE',round(ece,3),'ECE(p>0.1)',round(ece_hi,3),'domains>=1um',len(cent)); print('scans needed for 80%: guided',next((k for k,g in zip(K,guided) if g>=0.8),None),' random',next((k for k,g in zip(K,rand) if g>=0.8),None))
print('recall@10 guided',guided[9],'random',rand[9])
fig,ax=plt.subplots(1,2,figsize=(20,8))
a=[c[0] for c in cal]; b=[c[1] for c in cal]
ax[0].plot([0,1],[0,1],'--',color='0.5',lw=2,label='Perfect calibration'); ax[0].plot(a,b,'o-',color='tab:blue',ms=12,lw=3,label=f'BSD-based P(soft), ECE (p>0.1) = {ece_hi:.2f}')
ax[0].set_xlabel('Predicted probability of soft domain',fontsize=22); ax[0].set_ylabel('Observed fraction (FIRE)',fontsize=22); ax[0].set_title('(a) Is the confidence honest?',fontsize=23)
ax[0].legend(loc='upper left',fontsize=18,frameon=False); ax[0].set_xlim(0,1); ax[0].set_ylim(0,1)
ax[1].plot(K,np.array(guided)*100,'o-',color='tab:blue',lw=3,ms=9,label='BSD-guided 2x2 µm scans'); ax[1].plot(K,rand*100,'s-',color='0.5',lw=3,ms=8,label='Random 2x2 µm scans')
ax[1].set_xlabel('Number of FIRE scans',fontsize=22); ax[1].set_ylabel('Soft domains (≥1 µm) found (%)',fontsize=22); ax[1].set_title('(b) Measurement-plan efficiency',fontsize=23)
ax[1].legend(loc='lower right',fontsize=18,frameon=False); ax[1].set_ylim(0,105)
for a_ in ax: a_.tick_params(labelsize=19)
plt.tight_layout(); plt.savefig('eval_polymer.png',dpi=90)
