"""Figures 4, 8, 9, 10, 11 from verified aggregate data only (no test truth, no per-sample test errors)."""
import json
import numpy as np,pandas as pd
from style import *
T=ROOT.parents[2]  # Task_2.8
FACTS=T/'Phase_X_Final_Submission/_facts'
M=json.load(open(T/'Independent_Test_Evaluation/reports/test_aggregate_metrics.json'))['metrics']
AG=json.load(open(T/'Independent_Test_Evaluation/Post_Test_Failure_Analysis/aggregate_counts.json'))
def bar_labels(ax,bars,fmt,horiz=False,pad=3):
    for b in bars:
        v=b.get_width() if horiz else b.get_height()
        if horiz:ax.annotate(fmt(v),(v,b.get_y()+b.get_height()/2),xytext=(pad,0),textcoords='offset points',va='center',fontsize=8,color=TXT)
        else:ax.annotate(fmt(v),(b.get_x()+b.get_width()/2,v),xytext=(0,pad),textcoords='offset points',ha='center',fontsize=8,color=TXT)
# ---------------- Figure 4: dataset complexity ----------------
el=pd.read_csv(FACTS/'element_counts.csv',comment='#');ap=pd.read_csv(FACTS/'atoms_per_cell_distribution.csv',comment='#')
co=pd.read_csv(FACTS/'column_occupancy_distribution.csv',comment='#');fn=pd.read_csv(FACTS/'formula_nonuniqueness.csv',comment='#')
f,ax=plt.subplots(2,2,figsize=(10,7))
e=el.sort_values('n_atoms',ascending=False).head(20);a=ax[0,0];b=a.bar(e.element,e.n_atoms,color=C['blue'],width=0.7)
a.set_ylabel('atoms (count)');a.set_title('Top 20 of 61 elements by atom count (3,155 Train cells)');a.tick_params(axis='x',labelsize=7);panel(a,'a')
a=ax[0,1];b=a.bar(ap.n_atoms.astype(str),ap.n_samples,color=C['blue'],width=0.7);bar_labels(a,b,lambda v:f'{int(v)}')
a.set_xlabel('atoms per cell');a.set_ylabel('cells (count)');a.set_title('Atoms per cell (3,155 cells; mean 5.11, median 4)');panel(a,'b')
a=ax[1,0];x=np.arange(len(co));single=co.n_columns-co.n_mixed_element_columns
b1=a.bar(x,single,color=C['blue'],width=0.7,label='single-element column',edgecolor='white',linewidth=1)
b2=a.bar(x,co.n_mixed_element_columns,bottom=single,color=C['orange'],width=0.7,label='mixed-element column',edgecolor='white',linewidth=1)
for i,r in co.iterrows():a.annotate(f"{int(r.n_columns)}",(i,r.n_columns),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
a.set_yscale('log');a.set_ylim(20,40000);a.set_xticks(x,co.atoms_per_column.astype(str));a.set_xlabel('atoms in projected column (tol. 0.05 Å)');a.set_ylabel('columns (count, log scale)')
a.set_title('12,317 projected columns; 1,936 mix elements');a.legend(loc='upper right');panel(a,'c')
a=ax[1,1];fv=fn.set_index(['subset','metric']).value.astype(float)
s='all 3155 official-train cells'
labels=['cells whose reduced formula\nhas >1 cell atom count','cells with a ≤5 % ΣZ$^{1.7}$-equivalent\ntwo-column reassignment','cells with ≥1\nmixed-element column']
vals=[fv[(s,'cells_whose_formula_is_ambiguous')],fv[(s,'cells_scattering_equivalent_reassignment_5pct')],1011]
b=a.barh(labels,vals,color=[C['blue'],C['blue'],C['blue']],height=0.55);bar_labels(a,b,lambda v:f'{int(v)} / 3155 ({v/3155*100:.1f} %)',horiz=True)
a.set_xlim(0,1500);a.invert_yaxis();a.set_xlabel('cells (count)');a.set_title('Why formula + image are not enough');panel(a,'d')
f.tight_layout()
src=pd.concat([e.assign(panel='a')[['panel','element','n_atoms','n_samples']],ap.assign(panel='b'),co.assign(panel='c'),
               pd.DataFrame(dict(panel='d',label=[l.replace('\n',' ') for l in labels],value=vals,denominator=3155))],ignore_index=True)
src.to_csv(SRC/'Figure_04_dataset_complexity.csv',index=False)
save(f,'Figure_04_dataset_complexity',
 'Dataset complexity of the 3,155 labelled official-Train cells (the 352 test structures are not included). '
 '(a) Atom counts of the 20 most frequent of 61 elements. (b) Atoms per unit cell (2-12). (c) Atoms per projected column along [001] '
 '(columns = atoms within 0.05 Å in projection); 3,306 of 12,317 columns hold 2-5 atoms and 1,936 contain different elements. '
 '(d) 166 of 1,996 reduced formulas occur with more than one cell atom count (563 cells); 311 cells admit a composition-preserving '
 're-partition of two columns whose ideal weights W = ΣZ^1.7 differ by ≤ 5 %; 1,011 cells contain at least one mixed-element column.',
 ['_facts/dataset_facts.md (recomputed by _facts/compute_dataset_facts.py from 02_crystallographic_analysis/data/*.csv)','source_data/Figure_04_dataset_complexity.csv'])
# ---------------- Figure 8: quantitative performance ----------------
L=M['lattice'];J=M['jarvis_structurematcher'];Ca=M['cartesian'];N=M['N_total']
f,ax=plt.subplots(1,3,figsize=(13,3.8),gridspec_kw=dict(width_ratios=[1,1.6,1.2]))
a=ax[0];b=a.bar(['a','b','c'],[L['MAE_a'],L['MAE_b'],L['MAE_c']],color=C['blue'],width=0.6);bar_labels(a,b,lambda v:f'{v:.3f}')
a.axhline(0.3,color=TXT,ls='--',lw=1);a.text(2.35,0.305,'target a < 0.3 Å',ha='right',va='bottom',fontsize=8,color=TXT)
a.set_ylabel('MAE (Å)');a.set_ylim(0,0.4);a.set_title('Lattice length MAE (n = 352)');panel(a,'a')
a=ax[1];names=['complete valid prediction','exact cell composition','StructureMatcher matched (JARVIS)','Cartesian registered','Cartesian matched (c<5 %, site≤0.25 Å)','strict hit (matched and RMSD < 0.1 Å)']
vals=[M['complete_valid_predictions'],M['composition_equal_truth'],J['matched'],Ca['registered'],Ca['matched_c5pct_maxsite0p25'],Ca['strict_hits_rms_lt_0p1']]
b=a.barh(names,vals,color=[C['blue']]*5+[C['orange']],height=0.6);bar_labels(a,b,lambda v:f'{int(v)}/352 ({v/352*100:.1f} %)',horiz=True)
a.set_xlim(0,470);a.invert_yaxis();a.set_xlabel('samples (count, denominator 352)');a.set_title('Coverage');panel(a,'b')
a=ax[2];b=a.bar(['mean','median','atom-\npooled'],[Ca['mean_rmsd_registered'],Ca['median_rmsd_registered'],Ca['atom_pooled_rmsd_registered']],color=C['blue'],width=0.6)
bar_labels(a,b,lambda v:f'{v:.3f}');a.axhline(0.1,color=TXT,ls='--',lw=1);a.text(-0.45,0.088,'target 0.1 Å (not met)',ha='left',va='top',fontsize=8)
a.set_ylabel('Cartesian RMSD (Å)');a.set_ylim(0,0.36);a.set_title('Cartesian RMSD, 343 registered only');panel(a,'c')
f.text(0.5,-0.04,f"JARVIS normalised StructureMatcher RMSE = {J['normalised_rmse_mean_over_matched']:.4f} (dimensionless, mean over 343 matched; not Å).  "
       'Single pre-registered local evaluation of the frozen prediction; NOT an organiser-certified score (access to test answers not confirmed).',ha='center',fontsize=8,color=TXT2)
f.tight_layout()
pd.DataFrame([dict(metric='lattice_a_MAE_A',value=L['MAE_a'],denominator=352),dict(metric='lattice_b_MAE_A',value=L['MAE_b'],denominator=352),
 dict(metric='lattice_c_MAE_A',value=L['MAE_c'],denominator=352)]+[dict(metric=n,value=v,denominator=352) for n,v in zip(names,vals)]+
 [dict(metric='cartesian_mean_rmsd_A',value=Ca['mean_rmsd_registered'],denominator=343),dict(metric='cartesian_median_rmsd_A',value=Ca['median_rmsd_registered'],denominator=343),
  dict(metric='cartesian_atom_pooled_rmsd_A',value=Ca['atom_pooled_rmsd_registered'],denominator=343),
  dict(metric='jarvis_normalised_rmse_dimensionless',value=J['normalised_rmse_mean_over_matched'],denominator=343)]).to_csv(SRC/'Figure_08_quantitative_performance.csv',index=False)
save(f,'Figure_08_quantitative_performance',
 'Official-test performance of the frozen prediction independent_run_352.jsonl (single pre-registered local evaluation; the organisers have not confirmed '
 'permission for local access to the test answers, so this is not an official score). (a) Lattice length MAE over all 352 samples; the a < 0.3 Å target is met. '
 '(b) Coverage, denominator 352. (c) Cartesian RMSD statistics over the 343 registered structures only (not over 352); the 0.1 Å target is not met. '
 'The JARVIS StructureMatcher value is dimensionless and is not plotted on an Å axis.',
 ['Independent_Test_Evaluation/reports/test_aggregate_metrics.json (aggregate only)','source_data/Figure_08_quantitative_performance.csv'])
# ---------------- Figure 9: error distribution ----------------
D=pd.DataFrame(M['error_distribution']);f,a=plt.subplots(figsize=(7,3.6))
cols=[C['blue']]*6+[NEUTRAL];b=a.bar(D.bin,D['count'],color=cols,width=0.7,edgecolor=['white']*6+[TXT2],hatch=['']*6+['///'])
bar_labels(a,b,lambda v:f'{int(v)}');a.axvline(1.5,color=TXT,ls='--',lw=1);a.text(1.45,95,'0.1 Å',ha='right',fontsize=8)
a.set_xlabel('Cartesian RMSD bin (Å)');a.set_ylabel('test samples (count, n = 352)');a.set_title('Error distribution of the frozen prediction (352 = 343 registered + 9 unregistered)')
f.tight_layout();D.to_csv(SRC/'Figure_09_error_distribution.csv',index=False)
save(f,'Figure_09_error_distribution','Distribution of Cartesian RMSD (Å) over the 352 official-test samples (aggregate bins only). 160 samples (45.5 %) fall below 0.1 Å; '
 '9 structures could not be registered by the Cartesian scorer and are shown separately (hatched). Single local evaluation, not an organiser-certified score.',
 ['Independent_Test_Evaluation/reports/test_aggregate_metrics.json','source_data/Figure_09_error_distribution.csv'])
# ---------------- Figure 10: in-plane vs out-of-plane ----------------
f,a=plt.subplots(figsize=(6,3.6));x=np.arange(2);w=0.36
ip=[Ca['mean_inplane_xy_registered'],Ca['atom_pooled_inplane_xy_registered']];op=[Ca['mean_outofplane_z_registered'],Ca['atom_pooled_outofplane_z_registered']]
b1=a.bar(x-w/2-0.01,ip,w,color=C['blue'],label='in-plane (x, y)');b2=a.bar(x+w/2+0.01,op,w,color=C['orange'],label='out-of-plane (z)')
bar_labels(a,b1,lambda v:f'{v:.3f}');bar_labels(a,b2,lambda v:f'{v:.3f}')
a.set_xticks(x,['mean over samples','atom-pooled']);a.set_ylabel('RMSD component (Å)');a.set_ylim(0,0.3);a.legend(loc='upper left')
a.set_title('Out-of-plane error dominates (343 registered test samples)');f.tight_layout()
pd.DataFrame(dict(statistic=['mean','atom_pooled'],inplane_xy_A=ip,outofplane_z_A=op,denominator=343)).to_csv(SRC/'Figure_10_inplane_vs_outofplane.csv',index=False)
save(f,'Figure_10_inplane_vs_outofplane','In-plane (x, y) and out-of-plane (z) components of the Cartesian RMSD over the 343 registered test samples. '
 'The projected image constrains x, y directly; z enters only through crystallographic and chemical priors (H3, templates), because the simulator projects along [001]. '
 'Single local evaluation, not an organiser-certified score.',['Independent_Test_Evaluation/reports/test_aggregate_metrics.json','source_data/Figure_10_inplane_vs_outofplane.csv'])
# ---------------- Figure 11: failure mechanisms ----------------
S=AG['failure_subclass'];P=AG['projection_identifiability']
order=[('generation/continuous_parameters','Generation: continuous parameters\n(thickness, heights, c)','blue'),('generation/prototype_or_orbit_roles_absent','Generation: prototype /\nelement roles absent','blue'),
 ('generation/layer_order_absent','Generation: layer order absent','blue'),('generation/lattice_or_cell_basis_absent','Generation: lattice / cell absent','blue'),
 ('selection/picker_top10_has_strict_hit','Selection: strict hit in Top-10\nnot picked','orange'),('evaluator_correspondence/equivalent_structure_not_registered','Evaluator: primitive vs supercell\n(equivalent, not registered)','aqua')]
f,ax=plt.subplots(1,2,figsize=(12,4.2),gridspec_kw=dict(width_ratios=[1.3,1]))
a=ax[0];b=a.barh([o[1] for o in order],[S[o[0]] for o in order],color=[C[o[2]] for o in order],height=0.6);bar_labels(a,b,lambda v:f'{int(v)}',horiz=True)
a.invert_yaxis();a.set_xlabel('failure cases (count, of 31)');a.set_xlim(0,14);a.set_title('Failure class (26 generation · 2 selection · 3 evaluator)');panel(a,'a')
po=[('projection_degenerate','projection-degenerate\n(2D sims ≈ equal, 3D differs)'),('information_present_model_limitation','information present\n(model / candidate limitation)'),('inconclusive','inconclusive'),('no_truth_image_frame','no image-frame mapping')]
a=ax[1];b=a.barh([p[1] for p in po],[P[p[0]] for p in po],color=[C['violet'],C['blue'],NEUTRAL,NEUTRAL],height=0.6);bar_labels(a,b,lambda v:f'{int(v)}',horiz=True)
a.invert_yaxis();a.set_xlabel('failure cases (count, of 31)');a.set_xlim(0,17);a.set_title('Single-projection identifiability');panel(a,'b')
f.text(0.5,-0.05,'POST-TEST DIAGNOSTIC: 31 failure cases selected by error group (all 9 unregistered, all 5 > 1 Å, all 17 in 0.5–1 Å), not a random sample; '
       'counts do not generalise to all 352. Uses test answers whose local use the organisers have not confirmed; not used for any model change.',ha='center',fontsize=8,color=TXT2,wrap=True)
f.tight_layout()
pd.DataFrame([dict(panel='a',category=k,count=v,denominator=31) for k,v in S.items()]+[dict(panel='b',category=k,count=v,denominator=31) for k,v in P.items()]).to_csv(SRC/'Figure_11_failure_mechanisms.csv',index=False)
save(f,'Figure_11_failure_mechanisms','Post-test failure-mechanism diagnosis of 31 selected failure cases (not random; selected by error group). (a) Pre-defined hierarchical '
 'classification using the reconstructed frozen candidate pools (41/41 pools reproduce the frozen Top-10 and picks bit-identically). Candidate generation dominates; only '
 '4/31 cases have any strict hit in the full pool (all inside the Top-10). (b) Identifiability: forward simulations of predicted and true structures compared in a common '
 'lattice tile (SSIM, NRMSE) against the observed image. Diagnostic only; organisers have not confirmed permission to use the test answers locally.',
 ['Independent_Test_Evaluation/Post_Test_Failure_Analysis/aggregate_counts.json (counts only)','source_data/Figure_11_failure_mechanisms.csv'])
print('ok')
