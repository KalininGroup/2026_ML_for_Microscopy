from pathlib import Path
import io,zipfile,json,numpy as np,pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
O=Path('batch26');A=pd.read_csv(O/'accepted_recovery.csv');T=pd.read_csv(O/'target_decoy_trials.csv');F=pd.read_csv(O/'frame_recovery.csv');R=pd.read_csv(O/'reassessment.csv');V=pd.read_csv(O/'original_holdout_summary.csv')
out={'original_TIFF':664,'patterns_targeted':len(F),'threshold':20,'threshold_note':'Post-hoc stricter matched-template SNR threshold informed by observed decoys, not validated FDR or detector SNR. Decoys only estimate local background false detections; not false HKL assignments.','groups':{},'new_evaluable':int(R.new_evaluable.sum()),'new_combined_ten_mode_preference':int(R.new_preference.sum()),'new_combined_full16':int((R.new_preference.eq(1)&R.full16_augmented.eq(1)).sum()),'original_only_agreement':V.to_dict('records'),'new_confirmed':0,'new_HKL_exported':0}
for k,x in F.groupby('group'):
 y=A[A.group==k];t=T[T.group==k];v=R[R.group==k];tar=t[t.kind=='target'];dec=t[t.kind=='decoy'];nd=int((dec.accepted.eq(1)&dec.matched_SNR.ge(20)).sum());nt=len(y)
 out['groups'][k]=dict(frames=len(x),geometry_seed_eligible=int(x.orientation_eligible.sum()),targets=len(tar),decoys=len(dec),initial_target_pass=int(x.accepted_targets.sum()),initial_decoy_pass=int(x.accepted_decoys.sum()),retained_signals=nt,retained_nonpilot=int(y.pilot.eq(0).sum()),distinct_frames=int(y.frame.nunique()),previously_detected_rejected=int(y.new_local_detection.eq(0).sum()),no_previous_detection_within3px=int(y.new_local_detection.sum()),decoys_retained=nd,background_false_hit_fraction_proxy=float((nd+1)*len(tar)/(len(dec)*nt)),new_evaluable=int(v.new_evaluable.sum()),new_conditional_preference=int(v.new_preference.sum()))
out['totals']={'target_signals_retained':len(A),'nonpilot_signals':int(A.pilot.eq(0).sum()),'local_new_detections':int(A.new_local_detection.sum()),'previous_candidate_rejected':int(A.new_local_detection.eq(0).sum()),'frames_with_signal':int(A.frame.nunique()),'cohort_new_combined':28,'cohort_original_inequivalent_spots_associated_combined':485,'cohort_original_only_strict_new':26,'cohort_original_inequivalent_spots_associated_strict':470,'note':'25 original previous robust +3 conditional; only one new preserves unanimous original-only checks. Counts associated with patterns, not independently certified spot labels.'}
(O/'summary.json').write_text(json.dumps(out,indent=2))
fig,ax=plt.subplots(1,3,figsize=(15,4.9),layout='constrained')
labels=['41 no evaluables','89 sin resolver'];x=np.arange(2);new=[out['groups'][k]['no_previous_detection_within3px'] for k in ['not_evaluable','unresolved']];old=[out['groups'][k]['previously_detected_rejected'] for k in ['not_evaluable','unresolved']]
ax[0].bar(x,old,label='Previamente rechazadas',color='#719cb8');ax[0].bar(x,new,bottom=old,label='Sin detección previa (3 px)',color='#259b77');ax[0].set(xticks=x,xticklabels=labels,ylim=(0,46),ylabel='Señales candidatas',title='Recuperación dirigida · SNR ≥20')
for i in range(2):ax[0].text(i,old[i]+new[i]+.8,str(old[i]+new[i]),ha='center',fontweight='bold')
ax[0].legend(fontsize=8)
ax[1].bar(['Step 25','Step 26\ncriterio combinado','Step 26\ncontrol original*'],[25,28,26],color=['#6896ba','#249c7a','#d9a441']);ax[1].set(ylim=(0,33),ylabel='Patrones originales con preferencia',title='Preferencias condicionales')
for i,v in enumerate([25,28,26]):ax[1].text(i,v+.6,str(v),ha='center',fontweight='bold')
ax[1].text(.5,-.20,'*25 previos + 1 nuevo consistente\ncon reflexiones originales reservadas',transform=ax[1].transAxes,ha='center',fontsize=8)
fr=pd.read_csv('actual_diagnostic/frames.csv');name=fr.iloc[205].frame
with zipfile.ZipFile('raw_input/raw.zip') as z:im=np.array(Image.open(io.BytesIO(z.read(name))),float)
a=A[(A.frame==206)&(A.new_local_detection==1)].iloc[0];img=np.log1p(np.maximum(im,0));ax[2].imshow(img,cmap='gray',vmin=np.log1p(2),vmax=np.log1p(1200));ax[2].add_patch(Circle((a.x,a.y),8,fill=False,ec='#29d996',lw=1.8));ax[2].set(title='TIFF 206 · señal en píxeles originales',xticks=[],yticks=[]);ax[2].annotate('SNR 21.7',xy=(a.x,a.y),xytext=(310,425),color='#29d996',arrowprops={'arrowstyle':'->','color':'#29d996'})
fig.suptitle('Step 26 | Aspirina — Recuperación dirigida y control de fondo',fontsize=15,fontweight='bold');fig.savefig(O/'Step26_Weak_Recovery.png',dpi=175);plt.close(fig)
print(json.dumps(out,indent=2))
