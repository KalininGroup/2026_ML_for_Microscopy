from model import *
import hashlib,io,zipfile
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from html import escape
C=pd.read_csv(O/'combined_frame_results.csv');A=pd.read_csv(O/'additional_checks.csv')
N=pd.read_csv(O/'candidate_null.csv').groupby('frame').agg(null_exceed=('exceeds','sum'),null_robust_exceed=('robust_exceeds','sum'),null_N=('rep','count')).reset_index()
X=C.merge(A,on='frame',how='left').merge(N,on='frame',how='left')
X['new_status']='unresolved';X.loc[X.frame.isin(PREV),'new_status']='prior evidence'
X['new_branch']=''
X['measured_inequivalent']=[sum(canon(k)!=canon(k@g.T.T) for k in DATA[i]['h']) for i in X.frame]
for j,r in X.iterrows():
 if r.frame in PREV or r.scenario_consensus not in ('A','B'):continue
 b=r.scenario_consensus
 if r.pre_null!=b:X.loc[j,'new_status']='fails physical stress';continue
 if not all(r[m+'_extra_verdict']==b for m in ('base','dense','wide','low','high','nominal')):X.loc[j,'new_status']='fails alternate splits';continue
 # Additional conservative post-screen diagnostic: explicitly not pre-registered.
 # Broad and candidate-specific scrambles are not experimental label truth or FDR.
 if r.null_exceed/r.null_N>=.05:X.loc[j,'new_status']='scramble diagnostic fails';continue
 X.loc[j,'new_status']='new conditional evidence';X.loc[j,'new_branch']=b
X.to_csv(O/'frame_results.csv',index=False)
U=X[X.new_status.eq('new conditional evidence')];S=X[X.scenario_consensus.isin(['A','B'])&~X.frame.isin(PREV)]
old=int(X[X.frame.isin(PREV)].measured_inequivalent.sum());new=int(U.measured_inequivalent.sum());assert old==470
r0=X[X.frame.isin(PREV)];old_retain=int(r0.pre_null.eq(r0.prior_branch).sum());old_opp=int((r0.pre_null.isin(['A','B'])&r0.pre_null.ne(r0.prior_branch)).sum())
NX=pd.read_csv(O/'radial_orbit_null.csv');nn=NX.assign(selected=NX.verdict.isin(['A','B'])).groupby('rep').selected.sum()
all_audit=pd.read_csv(O/'all_664_audit.csv')
all_audit=all_audit.merge(X[['frame','new_status','new_branch','measured_inequivalent','pre_null']],how='left',on='frame')
all_audit.to_csv(O/'final_664_audit.csv',index=False)
out=dict(TIFF_total=664,original_candidate_frames=155,original_inequivalent_spots=1890,eligible_profiles=len(X),eligible_full16=int(X.base_tests.eq(16).sum()),prior_controls=len(PREV),pending_eligible=len(X)-len(PREV),pending_full16=int((X.base_tests.eq(16)&~X.frame.isin(PREV)).sum()),prior_control_reproduced=old_retain,prior_control_opposite=old_opp,prior_control_unresolved=len(PREV)-old_retain-old_opp,initial_new_consensus=len(S),new_after_physical_stress=int(S.pre_null.isin(['A','B']).sum()),new_after_alternate_splits=int(sum(r.pre_null in ('A','B') and all(r[m+'_extra_verdict']==r.pre_null for m in ['base','dense','wide','low','high','nominal']) for _,r in S.iterrows())),new_conditional_frames=len(U),new_frames=U[['frame','new_branch','measured_inequivalent','base_RMS_A','base_RMS_B','base_delta','null_exceed','null_N']].to_dict('records'),prior_measured_inequivalent=old,new_measured_inequivalent=new,cumulative_measured_inequivalent=old+new,cumulative_conditional_frames=len(PREV)+len(U),cumulative_fraction=(old+new)/1890,percentage_point_gain=100*new/1890,still_not_associated=1890-old-new,null_base_mean_selected=float(nn.mean()),null_base_max_selected=int(nn.max()),independently_certified=0,new_HKL_exported=0,notes='Count quality-passed inequivalent original measured HKL pairs, not true correctness. 26 prior conditional labels retained as historical evidence, not all reproduced by new criterion. Scramble gate (<5% raw exceedance in 199) is post-screen sensitivity, not a p-value or multiple-testing corrected FDR. Assumed voltage 200 kV and thickness range 2–120 nm; orientation covariance proxy.')
(O/'summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
# Reproducible frame 429 visual from original TIFF; no artificial spots.
v=DATA[429];r=v['r'];xy=r['xy'][v['good']].copy();xy[:,1]*=-1
impath=O/'frame429_snapshot.npz'
if not impath.exists():
 with zipfile.ZipFile('raw_input/raw.zip') as z:img=np.array(Image.open(io.BytesIO(z.read(g.fs[428]['frame']))))
 np.savez_compressed(impath,image=img,xy=xy)
snap=np.load(impath);img=snap['image'];xy=snap['xy']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
vals=[20,25,26,26,len(PREV)+len(U)]
ax[0,0].bar(['24','25','26','27','28'],vals,color=['#9aaec5']*4+['#15846d']);ax[0,0].set(ylim=(0,34),xlabel='Step',ylabel='Patrones originales',title='A · Patrones con evidencia condicional acumulada')
for j,t in enumerate(vals):ax[0,0].text(j,t+.5,str(t),ha='center',weight='bold')
vv=[old,new,1890-old-new];colors=['#4e769d','#15846d','#dfe5eb'];left=0
for k,t in enumerate(vv):
 ax[0,1].barh([0],[t],left=left,color=colors[k],height=.46)
 if k!=1:ax[0,1].text(left+t/2,0,str(t),ha='center',va='center',color='white' if k==0 else '#243547',weight='bold')
 else:ax[0,1].annotate('+'+str(t),(left+t/2,.2),xytext=(left+t/2,.64),ha='center',color='#15846d',weight='bold',arrowprops={'arrowstyle':'-','color':'#15846d'})
 left+=t
ax[0,1].set(xlim=(0,1890),ylim=(-.75,1),yticks=[],xlabel='1,890 spots ambiguos originales',title=f"B · Cobertura {old/1890:.1%} → {(old+new)/1890:.1%}")
ax[0,1].spines[['left','bottom']].set_visible(False)
S=S.sort_values('frame');xx=np.arange(len(S));w=.34
ax[1,0].bar(xx-w/2,S.base_RMS_A,w,label='A',color='#db8e5f');ax[1,0].bar(xx+w/2,S.base_RMS_B,w,label='B',color='#4189b2');ax[1,0].set(xticks=xx,xticklabels=[str(i)+(' ✓' if i in set(U.frame) else ' ×') for i in S.frame],title='C · Error en intensidades reservadas · modelo base',ylabel='RMS log(I)',xlabel='TIFF · ✓ retiene / × no retiene');ax[1,0].legend(frameon=False)
ax[1,1].imshow(np.log1p(img.astype(float)),cmap='gray',vmin=np.log1p(3),vmax=np.log1p(1200))
for x,y in xy:ax[1,1].add_patch(Circle((x,y),6.5,fill=False,lw=.8,ec='#50e3be'))
ax[1,1].set(title='D · TIFF 429: 19 spots observados; 16 inequivalentes',xticks=[],yticks=[])
fig.suptitle('Step 28 | Aspirina — Discriminación A/C con incertidumbre de orientación y espesor',fontsize=14,weight='bold')
fig.savefig(O/'Step28_Ambiguity.png',dpi=170);plt.close(fig)
# Local one-file interactive result viewer, no server required, no external dependencies.
status_es={'new conditional evidence':'Nuevo · condicional','unresolved':'Sin resolver','prior evidence':'Evidencia previa','fails physical stress':'Falla sensibilidad física','fails alternate splits':'Falla nuevas particiones','scramble diagnostic fails':'Falla control de desorden'}
rows=[]
for _,r in X.iterrows():
 st=status_es[r.new_status];br=r.new_branch or (r.prior_branch if isinstance(r.prior_branch,str) else '—'); br=br or '—'
 rows.append(f"<tr data-status='{escape(st)}'><td>{int(r.frame)}</td><td>{escape(st)}</td><td>{escape(br)}</td><td>{int(r.measured_inequivalent)}</td><td>{r.geom_rms_A:.3f}</td><td>{r.geom_rms_B:.3f}</td><td>{r.base_RMS_A:.3f}</td><td>{r.base_RMS_B:.3f}</td><td>{('%.1f%%'%(100*r.null_exceed/r.null_N)) if pd.notna(r.null_N) else '—'}</td></tr>")
html=f"""<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Aspirina · Step 28</title>
<style>*{{box-sizing:border-box}}body{{font:15px system-ui;background:#f4f6f9;color:#203447;margin:0}}main{{max-width:1100px;padding:30px;margin:auto}}h1{{font-size:28px;margin:0 0 8px}}p{{line-height:1.5}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:22px 0}}.card{{background:#fff;border:1px solid #dbe3ea;border-radius:12px;padding:18px}}.card strong{{display:block;font-size:29px;margin:6px 0;color:#137967}}.scroll{{overflow:auto;background:#fff;border:1px solid #dbe3ea;border-radius:12px;max-height:560px}}table{{border-collapse:collapse;width:100%;white-space:nowrap}}th,td{{text-align:left;padding:11px;border-bottom:1px solid #e4e9ef}}th{{background:#eaf0f6;position:sticky;top:0;cursor:pointer}}tr[data-status='Nuevo · condicional']{{background:#e0f6ed;font-weight:600}}input,select{{font:inherit;padding:9px;margin:6px 8px 12px 0;border:1px solid #bbc9d6;border-radius:7px;background:white}}small{{color:#506273}}img{{max-width:100%;border-radius:10px}}footer{{margin-top:14px}}</style><main><h1>Step 28 · Ambigüedad A/C</h1><p>Difracción electrónica · Aspirina · 664 TIFF auditados. Solo spots observados previamente.</p><div class="cards"><div class="card">Patrones originales ambiguos<strong>155</strong></div><div class="card">Nuevas preferencias condicionales<strong>+{len(U)}</strong></div><div class="card">Spots originales asociados<strong>{old+new} / 1890</strong></div><div class="card">Cobertura condicional<strong>{(old+new)/1890:.2%}</strong></div></div><p><b>RMS geométrico:</b> error de posición en píxeles. <b>RMS log(I):</b> error predictivo de intensidad en reflexiones reservadas; menor es mejor. El porcentaje de desorden es una prueba diagnóstica, no una probabilidad de error. A/B conserva la convención HKL del Step 07.</p><img src="Step28_Ambiguity.png" alt="Resultados Step 28"><h2>Patrones evaluables</h2><label>TIFF <input id="q" placeholder="Ej. 429" inputmode="numeric"></label><label>Estado <select id="s"><option value="">Todos</option>{''.join('<option>'+escape(v)+'</option>' for v in status_es.values())}</select></label><div class="scroll"><table><thead><tr>{''.join('<th>'+h+'</th>' for h in ['TIFF','Estado','A/B','Spots inequivalentes','Geom. A (px)','Geom. B (px)','RMS log A','RMS log B','Desorden'])}</tr></thead><tbody>{''.join(rows)}</tbody></table></div><footer><small>Las preferencias son evidencia interna condicional, no una certificación contra ground truth. El conteo acumulado conserva 26 preferencias de etapas anteriores; 19 se reproducen estrictamente aquí, 7 no son concluyentes, ninguna invierte la elección. No se exportaron HKL nuevos.</small></footer></main><script>const q=document.querySelector('#q'),s=document.querySelector('#s'),b=document.querySelector('tbody');function filter(){{for(const r of b.rows)r.hidden=!(r.cells[0].textContent.includes(q.value)&&(!s.value||r.dataset.status===s.value))}}q.oninput=s.onchange=filter;let dir=1;document.querySelectorAll('th').forEach((h,i)=>h.onclick=()=>{{dir=-dir;[...b.rows].sort((a,c)=>dir*a.cells[i].textContent.localeCompare(c.cells[i].textContent,undefined,{{numeric:true}})).forEach(r=>b.append(r));filter()}});</script>"""
(O/'step28.html').write_text(html)
