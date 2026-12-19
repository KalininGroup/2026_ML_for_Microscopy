from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('batch24');s=json.loads((O/'summary.json').read_text());df=pd.read_csv(O/'frame_results.csv');base=pd.read_csv('batch23/heldout_intensity_check.csv')
d=df.merge(base[['frame','heldout_log_RMS_A','heldout_log_RMS_B']],on='frame')
k=np.where(d.previous=='A',d.heldout_log_RMS_A,d.heldout_log_RMS_B);v=np.where(d.previous=='A',d.dense_1deg_test_RMS_A,d.dense_1deg_test_RMS_B)
s['dense_vs_kinematic_preferred_branch']={'median_kinematic_RMS':float(np.median(k)),'median_dynamical_RMS':float(np.median(v)),'dynamical_better':int((v<k).sum()),'note':'Same held-out groups, different floor/nuisance models; descriptive log error, not independent accuracy.'}
s['strict_A_B_counts']={key:int(((df.previous==key)&(df.all_modes_retain==1)).sum()) for key in ['A','B']}
s['strict_full_16_directions']=int(((df.all_modes_retain==1)&(df.dense_1deg_tests==16)).sum())
s['strict_candidate_full16']=int(((df.all_modes_retain==1)&(df.dense_1deg_tests==16)&(df.prior_candidate==1)).sum())
s['dense_case580']=df[df.frame==580][['previous','dense_1deg_same','dense_1deg_test_RMS_A','dense_1deg_test_RMS_B','dense_1deg_median_t_A','dense_1deg_median_t_B','all_modes_retain','expanded_dense_log_rms']].to_dict('records')[0]
(O/'summary.json').write_text(json.dumps(s,indent=2))
fig,ax=plt.subplots(1,3,figsize=(15,5),layout='constrained')
labels=['96 haces\n1°','160 haces\n1°','0.8°','1.2°','256 haces\n1°','320 haces\n1°','Tilt +x','Tilt −x','Tilt +y','Tilt −y'];ms=list(s['modes']);nn=[s['modes'][n]['retained'] for n in ms]
bars=ax[0].barh(np.arange(len(labels)),nn,color=['#9bb1c3']*4+['#268a87']*6);ax[0].set(yticks=np.arange(len(labels)),yticklabels=labels,xlim=(0,45),xlabel='Preferencias previas retenidas (de 42)',title='Sensibilidad del modelo dinámico');ax[0].invert_yaxis();ax[0].bar_label(bars,padding=3)
funnel=[155,32,s['all_modes_retain_prior_candidates'],0];yy=np.arange(4);b=ax[1].barh(yy,funnel,color=['#9aa5b1','#348bb5','#1b757c','#777']);ax[1].set(yticks=yy,yticklabels=['Ambiguos originales','Step 23, particiones','Step 24, todos escenarios','Certificados independ.'],xlim=(0,175),title='Embudo de candidatos originales');ax[1].invert_yaxis();ax[1].bar_label(b,padding=3)
q=pd.read_csv(O/'fixed_thickness_comparison.csv');q=q[(q.frame==580)&(q['mode']=='dense_1deg')];ax[2].plot(q.thickness_nm,q.RMS_A,'o-',color='#dc9237',label='A');ax[2].plot(q.thickness_nm,q.RMS_B,'o-',color='#2b83b4',label='B');ax[2].set(xlabel='Espesor simulado (nm)',ylabel='RMS log-intensidad (ajuste total)',title='TIFF 580 · 1°, 320 haces máx.');ax[2].legend()
fig.suptitle('Step 24 | Aspirina — Sensibilidad dinámica de ambigüedad A/C',fontsize=15,fontweight='bold');fig.savefig(O/'Step24_Dynamic_PED.png',dpi=180);plt.close(fig)
print(json.dumps(s,indent=2))
