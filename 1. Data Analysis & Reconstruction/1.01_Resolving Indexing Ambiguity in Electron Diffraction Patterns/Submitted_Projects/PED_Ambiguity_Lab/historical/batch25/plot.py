from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('batch25');s=json.loads((O/'summary.json').read_text());f=pd.read_csv(O/'frame_results.csv');n=pd.read_csv(O/'nuisance_sensitivity.csv')
new=f[(f.new_vs_step24==1)&(f.prior_candidate==1)].merge(n[['frame','bounded_slope_dense_RMS_A','bounded_slope_dense_RMS_B','scale_only_all_modes']],on='frame')
fig,ax=plt.subplots(1,3,figsize=(14.4,4.9),layout='constrained')
a=ax[0];labels=['Ambiguos originales','Evaluables híbridos','Step 24 robustos','Step 25 robustos','Certificados'];v=[155,114,20,25,0];bars=a.barh(range(len(v)),v,color=['#97a7b5','#709bbc','#2f8eba','#15936f','#777']);a.invert_yaxis();a.set(yticks=range(len(v)),yticklabels=labels,xlim=(0,175),title='Candidatos originales');a.bar_label(bars,padding=4)
a=ax[1];names=['Step 24 (42 evaluados)','Step 25 (175 evaluados)'];old=[20,25];other=[1,3];x=np.arange(2);a.bar(x,old,label='De los 155 originales',color='#1b9073');a.bar(x,other,bottom=old,label='Otros candidatos provisionales',color='#90abc2');a.set(xticks=x,xticklabels=names,ylim=(0,33),ylabel='Preferencias robustas',title='Ampliación del cálculo');a.legend(fontsize=8,loc='upper left');a.text(0,21.6,'21',ha='center',fontweight='bold');a.text(1,28.6,'28',ha='center',fontweight='bold')
a=ax[2];x=np.arange(len(new));a.bar(x-.18,new.bounded_slope_dense_RMS_A,.36,label='A',color='#d59043');a.bar(x+.18,new.bounded_slope_dense_RMS_B,.36,label='B',color='#2b83b4');a.set(yscale='log',xticks=x,xticklabels=[str(i)+' → '+j for i,j in zip(new.frame,new.dynamic_robust_preference)],ylabel='RMS log-intensidad (escala log)',title='5 nuevos candidatos originales');a.legend();a.set_ylim(.5,60)
fig.suptitle('Aspirina · Step 25 | Evaluación extendida con difracción dinámica',fontsize=15,fontweight='bold');fig.savefig(O/'Step25_Expanded_Dynamic.png',dpi=180);plt.close(fig)
