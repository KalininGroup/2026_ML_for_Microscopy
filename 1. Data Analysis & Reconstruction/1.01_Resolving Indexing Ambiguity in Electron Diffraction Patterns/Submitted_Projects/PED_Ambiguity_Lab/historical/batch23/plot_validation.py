import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0,'batch21')
import graph_eval as g
O=Path('batch23')
m=json.loads((O/'summary.json').read_text());d=pd.DataFrame(m['synthetic_metrics'])
fig,ax=plt.subplots(1,3,figsize=(15,5.1),layout='constrained')
labels=['Geometry','PCA_geometry','PCA_intensity','PCA_hybrid']
x=np.arange(4)
for j,mode in enumerate(['moderate','heavy']):
 vals=d[d.scenario==mode].set_index('model').loc[labels].accuracy*100
 vals=np.array(vals);bars=ax[0].bar(x+(j-.5)*.35,vals,.35,label={'moderate':'Moderado','heavy':'Fuerte'}[mode],color=['#2b83b4','#d59043'][j])
 ax[0].bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
ax[0].set(xticks=x,xticklabels=['Geom.','PCA G','PCA I','PCA G+I'],ylim=(0,110),ylabel='Acierto en simulaciones (%)',title='Controles con verdad conocida');ax[0].legend(loc='lower right');ax[0].axhline(50,ls=':',color='gray')
n=[155,114,74,32,0];y=np.arange(5)
ax[1].barh(y,n,color=['#9aa5b1','#699cb6','#348bb5','#1b757c','#6a7075']);ax[1].set(yticks=y,yticklabels=['Candidatos originales','Datos evaluables','Preferencia híbrida','Coincide en particiones','Certificación externa'],xlim=(0,180),title='Embudo experimental (155 candidatos)');ax[1].invert_yaxis()
for i,j in enumerate(n):ax[1].text(j+3,i,str(j),va='center',fontweight='bold')
t=pd.read_csv(O/'structure_observations.csv');t=t[t.frame==580];h=t[['h','k','l']].to_numpy();ht=h@g.T.T
q=(np.linalg.norm(h@g.B.T,axis=1)+np.linalg.norm(ht@g.B.T,axis=1))/2;H=np.c_[np.ones(len(q)),(q-q.mean())/q.std()];I=t[['F2_A','F2_B']].to_numpy().T;L=np.log(I+.03*np.median(I[I>1e-12]));obs=np.log(t.intensity_counts.to_numpy())
# cross-prediction for one deterministic split, fitting nuisance only on the other half.
orb=[g.orbit(k) for k in h];groups=sorted(set(orb));order=np.random.default_rng(23232+580).permutation(len(groups));groupA={groups[j] for j in order[:len(groups)//2]};te=np.array([v in groupA for v in orb])
pred=[]
for b in range(2):
 p=np.empty(len(q))
 for train in (te,~te):p[~train]=L[b,~train]+H[~train]@np.linalg.lstsq(H[train],obs[train]-L[b,train],rcond=None)[0]
 pred.append(p)
lo=min(obs.min(),min(p.min() for p in pred));hi=max(obs.max(),max(p.max() for p in pred))
ax[2].scatter(obs,pred[0],label='A',marker='o',facecolors='none',edgecolors='#d59043');ax[2].scatter(obs,pred[1],label='B',marker='x',color='#2b83b4')
ax[2].plot([lo,hi],[lo,hi],':',color='gray');ax[2].legend();ax[2].set(xlabel='ln(intensidad medida)',ylabel='ln(intensidad predicha)',title='TIFF 580 · predicción de spots reservados')
fig.suptitle('Aspirina — Step 23: Intensidad aporta evidencia, no certificación de HKL',fontsize=15,fontweight='bold')
fig.savefig(O/'Step23_Validacion.png',dpi=180);plt.close(fig)
