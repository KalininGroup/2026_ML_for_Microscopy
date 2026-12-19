"""Build the experimental Step20 report from computed tables."""
import csv,io,json,collections,zipfile,html,hashlib,base64
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
P=Path('batch20')
def read(n):return list(csv.DictReader((P/n).open()))
sc=read('frame_screen.csv');cond=read('conditional_tests.csv');bl=read('blind_tests.csv');st=read('calibration_stress.csv');ct=read('synthetic_controls.csv');ident=read('identifiability.csv');null=read('exact_null.csv');loc=read('consensus_centers.csv')
audit=list(csv.DictReader(open('actual_diagnostic/step18/expanded_observation_audit.csv')));fr=list(csv.DictReader(open('actual_diagnostic/frames.csv')))
def nmean(vals):return float(np.mean(vals)) if len(vals) else None
def stress_pass(z,branch='A'):
 return float(z['score'])*(1 if branch=='A' else -1)>=9 and (float(z['lo'])>0 if branch=='A' else float(z['hi'])<0) and float(z['gate_'+branch])>=.85 and float(z[branch])<=1.25
table=[]
for r in sc:
 i=int(r['frame']);b=[s for s in bl if int(s['frame'])==i and int(s['seed']) in (3011,4093,5209)];a=[s for s in cond if int(s['frame'])==i and int(s['seed']) in (2000,9000,18000) and s['calibration']=='crossfit'];l=[s for s in loc if int(s['frame'])==i]
 p=next((s for s in ident if int(s['frame'])==i),None);row=dict(frame=i,pilot=int(r['pilot']),filename=fr[i-1]['frame'],refined_spots=len(l),common_spots=int(r['n']),original=r['original'],consensus=r['consensus'],status='unresolved',reason=r['reason'],gap_px=float(p['gap_min_px']) if p else None,median_model_shift_px=float(np.median([float(s['shift_px']) for s in l])) if l else None)
 if r['consensus'] in ('A','B'):
  row['status']='conditional_preference_only'
 for method in ('original','consensus'):
  z=[s for s in a if s['method']==method];t=[s for s in b if s['method']==method]
  row[method+'_rms_A']=nmean([float(s['A']) for s in z]);row[method+'_rms_B']=nmean([float(s['B']) for s in z]);row[method+'_matches']=sum(int(s['test_matches']) for s in t);row[method+'_test']=sum(int(s['test']) for s in t)
  v=[float(s['delta_old_B_minus_A']) for s in bl if int(s['frame'])==i and s['method']==method and s['delta_old_B_minus_A']!='']
  row[method+'_blind_A']=sum(z>0 for z in v);row[method+'_blind_B']=sum(z<0 for z in v);row[method+'_blind_evaluable']=len(v)
 zz=[s for s in st if int(s['frame'])==i];row['stress_pass']=sum(stress_pass(s,r['consensus'] if r['consensus'] in ('A','B') else 'A') for s in zz);row['stress_total']=len(zz)
 if r['consensus']=='not_evaluable':row['status']='not_evaluable'
 table.append(row)
with (P/'frame_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
new=[s for s in table if not s['pilot']];idnew=[s for s in ident if int(s['frame']) not in (53,99)];basic=[s for s in bl if int(s['frame']) not in (53,99) and int(s['seed']) in (3011,4093,5209)]
bench={}
for m in ('original','consensus'):
 a=[s for s in basic if s['method']==m];bench[m]=dict(frames=len({s['frame'] for s in a}),runs=len(a),matched=sum(int(s['test_matches']) for s in a),test=sum(int(s['test']) for s in a),penalized_rms=float(np.sqrt(sum(int(s['test'])*float(s['test_penalized_rms'])**2 for s in a)/sum(int(s['test']) for s in a))))
rms={}
for c in ('nominal','crossfit'):
 rms[c]={}
 for m in ('original','consensus'):
  a=[s for s in cond if s['method']==m and s['calibration']==c and int(s['seed']) in (2000,9000,18000) and int(s['frame']) not in (53,99)]
  rms[c][m]=float(np.sqrt(sum(int(s['n'])*(float(s['A'])**2+float(s['B'])**2)/2 for s in a)/sum(int(s['n']) for s in a)))
summary=dict(all_patterns=664,candidate_patterns=155,new_eval_patterns=153,refined_spots=len(loc),at_least_4_models=sum(int(s['successful_models'])>=4 for s in loc),conditional_evaluable=sum(s['consensus']!='not_evaluable' for s in table),new_conditional_evaluable=sum(s['consensus']!='not_evaluable' for s in new),original_screened=[s['frame'] for s in table if s['original'] in ('A','B')],consensus_screened=[s['frame'] for s in table if s['consensus'] in ('A','B')],new_consensus_only=[s['frame'] for s in new if s['consensus'] in ('A','B') and s['original'] not in ('A','B')],certified_patterns=0,new_exported_I=0,blind_benchmark=bench,conditional_rms_both_branches=rms,synthetic_counts={m:dict(collections.Counter(s['outcome'] for s in ct if s['mode']==m)) for m in sorted({s['mode'] for s in ct})},null_evaluable=sum(s['status']=='null' for s in null),null_max_abs_delta=max(float(s['abs_delta']) for s in null if s['status']=='null'),identifiability_templates=len(idnew),median_noise_free_gap_px=float(np.median([float(s['gap_min_px']) for s in idnew])),median_observed_fit_rms_px=float(np.median([min(float(s['observed_fit_rms_A_px']),float(s['observed_fit_rms_B_px'])) for s in idnew])),warning='No definite A/B assignment, no HKL promoted; repeated partitions are not independent; paired HKLs conditional; controls are geometric approximations, not dynamical PED or ASTAR benchmark.')
(P/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
# Figure: actual patterns and the honest benchmark.
fig=plt.figure(figsize=(13.5,10.5),layout='constrained');gs=fig.add_gridspec(2,3,height_ratios=[1.05,1])
fig.suptitle('Aspirina · Step 20 | validación geométrica de 155 candidatos',fontsize=18,fontweight='bold')
with zipfile.ZipFile('raw_input/raw.zip') as z:
 for j,i in enumerate((164,580)):
  a=fig.add_subplot(gs[0,j]);im=np.array(Image.open(io.BytesIO(z.read(fr[i-1]['frame']))));a.imshow(np.log1p(im),cmap='gray',vmin=0,vmax=7)
  rr=[s for s in audit if int(s['frame'])==i and s['source']=='original' and s['geometry_B_pass']=='1']
  a.scatter([float(s['x_px']) for s in rr],[float(s['y_px']) for s in rr],facecolors='none',edgecolors='#35def0',s=65,lw=.8)
  a.set_title(f'Patrón {i} · {len(rr)} spots comunes A/B');a.set_xlabel('x (px)');a.set_ylabel('y (px)')
a=fig.add_subplot(gs[0,2]);a.set_title('Prueba de calibración: 24 escenarios');ids=[53,99,164,580];passv=[next(s['stress_pass'] for s in table if s['frame']==i) for i in ids]
y=np.arange(4);a.barh(y,[24]*4,color='#e6e9ef');a.barh(y,passv,color=['#319b7a' if v==24 else '#e5a23d' for v in passv]);a.set_yticks(y,[str(i) for i in ids]);a.invert_yaxis();a.set_xlim(0,27)
for j,n in enumerate(passv):a.text(n+.35,j,f'{n}/24',va='center',fontsize=10)
a.set_xlabel('Escenarios que superan todo el criterio');a.grid(axis='x',alpha=.2)
a=fig.add_subplot(gs[1,0]);a.set_title('Indexación desde cero: validación');a.bar(['Original','Consenso'],[bench['original']['matched'],bench['consensus']['matched']],color=['#75879b','#279b81']);a.set_ylim(0,3895);a.axhline(3895,color='#848b95',ls='--');a.text(.5,3825,'3,895 observaciones reservadas',ha='center',va='top',fontsize=9)
for j,v in enumerate([1619,1619]):a.text(j,v+90,f'{v:,}',ha='center',weight='bold')
a.set_ylabel('Coincidencias acumuladas');a.grid(axis='y',alpha=.18)
a=fig.add_subplot(gs[1,1]);a.set_title('Controles con verdad conocida');modes=['ideal_0.15px','empirical_plus_calibration_stress'];bot=np.zeros(2)
for outcome,color,label in [('correct','#279b81','Correcto'),('wrong','#c43b4e','Incorrecto'),('unresolved','#e5a23d','Sin decisión'),('not_evaluable','#a9b3c3','No evaluable')]:
 v=[summary['synthetic_counts'][m].get(outcome,0) for m in modes];a.bar([0,1],v,bottom=bot,color=color,label=label);bot+=v
a.set_xticks([0,1],['Ideal','Ruido empírico\n+ estrés']);a.set_ylim(0,85);a.set_ylabel('Simulaciones');a.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.35),ncol=2,frameon=False)
a=fig.add_subplot(gs[1,2]);a.set_title('Separación métrica vs. error observado')
gap=np.array([float(s['gap_min_px']) for s in idnew]);err=np.array([min(float(s['observed_fit_rms_A_px']),float(s['observed_fit_rms_B_px'])) for s in idnew])
a.scatter(np.maximum(gap,1e-7),err,s=16,alpha=.65,color='#496b94');a.set_xscale('log');a.set_xlabel('Brecha A/B ideal tras reoptimizar R (px)');a.set_ylabel('RMS observado (px)');a.set_xlim(7e-8,.3);a.axvline(np.median(gap),c='#e5a23d',ls='--',label=f'Mediana brecha {np.median(gap):.3f}');a.axhline(np.median(err),c='#279b81',ls='--',label=f'Mediana RMS {np.median(err):.3f}');a.legend(fontsize=7,loc='lower left');a.grid(alpha=.2)
fig.savefig(P/'Step20_Validacion_Aspirina.png',dpi=140)
# Single offline HTML report; table search and status filters.
encoded=base64.b64encode((P/'Step20_Validacion_Aspirina.png').read_bytes()).decode()
payload=json.dumps(table,ensure_ascii=False).replace('</','<\\/')
s=summary
doc='''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Step 20 — Validación de ambigüedad</title><style>
:root{color-scheme:dark;--bg:#0e1721;--panel:#182635;--line:#304356;--text:#e8eff5;--muted:#a8bacb;--amber:#ffd07e;--green:#7bd9b7}*{box-sizing:border-box}body{margin:0;background:var(--bg);font:15px/1.5 system-ui,sans-serif;color:var(--text)}main{max-width:1260px;margin:auto;padding:28px 24px 55px}h1{font-size:clamp(24px,3vw,36px);margin:0 0 8px}h2{font-size:20px;margin:24px 0 12px}p{margin:7px 0;color:var(--muted)}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:24px 0}.card{border:1px solid var(--line);background:var(--panel);border-radius:12px;padding:15px}.card strong{display:block;font-size:28px;margin-top:5px}.card span{color:var(--muted);font-size:13px}.alert{border-left:4px solid var(--amber);background:#342a20;padding:14px 18px;border-radius:6px;color:#ffe4b5}.chart{background:#fff;border-radius:10px;width:100%;display:block}.tools{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}.tools label{display:flex;flex-direction:column;color:var(--muted);font-size:13px;gap:5px}input,select{border:1px solid var(--line);border-radius:7px;padding:10px;background:var(--panel);color:var(--text);font:inherit}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:left}th,td{padding:10px;border-bottom:1px solid var(--line);white-space:nowrap}th{background:var(--panel);position:sticky;top:0;font-size:12px;color:var(--muted)}td{font-size:13px}tr:hover td{background:#1b2b3b}.wrap{overflow:auto;max-height:560px;border:1px solid var(--line);border-radius:8px}.good{color:var(--green);font-weight:600}.warn{color:var(--amber)}footer{margin-top:30px;color:var(--muted);font-size:13px}@media(max-width:600px){main{padding:16px}}
</style><main><h1>Step 20 · Validación de ambigüedad</h1><p>664 TIFF experimentales · Refinamiento subpíxel por consenso · Comparación geométrica sin factores de estructura.</p><div class="cards"><div class="card"><span>Patrones candidatos</span><strong>155</strong></div><div class="card"><span>Spots reajustados</span><strong>4,227</strong></div><div class="card"><span>Preferencias condicionales</span><strong>4</strong></div><div class="card"><span>Ambigüedades certificadas</span><strong>0</strong></div></div><div class="alert"><b>No se exportaron nuevos HKL.</b> El método detectó evidencia preliminar en 53, 99, 164 y 580, pero las pruebas de calibración y reindexación no permiten certificar las nuevas preferencias. Los patrones 53 y 99 fueron pilotos.</div><h2>Resultados y controles</h2><img class="chart" alt="Gráficas experimentales, controles y comparación métrica" src="data:image/png;base64,IMAGE"><h2>Explorar los 155 patrones</h2><p>Las coincidencias reservadas son acumuladas de tres particiones agrupadas, no HKL únicos. El conteo de preferencia A se refiere sólo a particiones con etiquetas alineables.</p><div class="tools"><label>Buscar patrón o TIFF<input id="q" placeholder="Ej. 164"></label><label>Estado<select id="f"><option value="">Todos</option><option value="conditional_preference_only">Preferencia condicional</option><option value="unresolved">Sin resolver</option><option value="not_evaluable">No evaluable</option></select></label></div><p id="count"></p><div class="wrap"><table><thead><tr><th>Patrón</th><th>Spots</th><th>Comunes</th><th>Original</th><th>Consenso</th><th>Coinc. orig.</th><th>Coinc. nuevo</th><th>Prueba ciega A</th><th>Estrés</th><th>Brecha ideal (px)</th></tr></thead><tbody id="rows"></tbody></table></div><footer>La calibración es exploratoria; los controles sintéticos no simulan difracción dinámica. Todas las preferencias permanecen sin certificar. Los patrones 53 y 99 están excluidos de las métricas globales de evaluación y del entrenamiento de la calibración.</footer></main><script>
const data=PAYLOAD;const tr=document.getElementById('rows'),q=document.getElementById('q'),f=document.getElementById('f');function esc(x){return String(x).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;')}function lab(x){return x==='A'||x==='B'?'<span class="good">'+x+'</span>':x==='not_evaluable'?'No evaluable':'Sin resolver'}function render(){let t=q.value.trim().toLowerCase();let v=data.filter(x=>(!f.value||x.status===f.value)&&(!t||String(x.frame).includes(t)||x.filename.toLowerCase().includes(t)));document.getElementById('count').textContent=v.length+' patrones';tr.innerHTML=v.map(x=>'<tr><td>'+x.frame+(x.pilot?' (piloto)':'')+'</td><td>'+x.refined_spots+'</td><td>'+x.common_spots+'</td><td>'+lab(x.original)+'</td><td>'+lab(x.consensus)+'</td><td>'+x.original_matches+'/'+x.original_test+'</td><td>'+x.consensus_matches+'/'+x.consensus_test+'</td><td>'+(x.consensus_blind_evaluable?x.consensus_blind_A+'/'+x.consensus_blind_evaluable:'—')+'</td><td>'+(x.stress_total?x.stress_pass+'/'+x.stress_total:'—')+'</td><td>'+(x.gap_px===null?'—':x.gap_px.toFixed(4))+'</td></tr>').join('')}q.addEventListener('input',render);f.addEventListener('change',render);render();
</script></html>'''
(P/'Step20_Validacion_Aspirina.html').write_text(doc.replace('IMAGE',encoded).replace('PAYLOAD',payload),encoding='utf-8')
print(json.dumps(summary,indent=2))
