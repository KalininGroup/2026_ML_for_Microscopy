"""Generate LithoGuard_Explorer_v2.html: a self-contained, offline, interactive
evidence explorer built only from measured results in results_v2/ and the agent
run files. No network access is needed to view it."""
from pathlib import Path
import base64, csv, json

ROOT = Path(__file__).parent
R = ROOT / "results_v2"


def img(p):
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def num(v):
    try:
        f = float(v)
        return round(f, 5)
    except (TypeError, ValueError):
        return v


summary = json.loads((R / "summary_v2.json").read_text())
rows = [{k: num(v) for k, v in r.items() if k in ("family", "truth", "geometry", "seed", "method", "IoU", "mean_dose", "edge_nm", "diagnostics")}
        for r in csv.DictReader((R / "benchmark_v2.csv").open())]
logs = []
for line in (R / "policy_logs.jsonl").open():
    l = json.loads(line)
    pol = l["policy"]
    logs.append(dict(family=l["family"], truth=l["truth"], geometry=l["geometry"], seed=l["seed"],
                     truth_params=l["truth_params"], v1=l["v1_estimate"],
                     v2={k: l["v2_single"][k] for k in ("dx", "dy", "gain", "core", "fraction", "misfit_ratio", "noise_sigma", "noise_sigma_modelfree")},
                     drift_test=pol.get("drift_test"), choice=pol["choice"], candidates=pol["candidates"],
                     predicted_drift=pol["predicted_drift"], drift_sigma=pol["drift_sigma"],
                     second_coupon=pol["diagnostics"][1]["coupon"] if len(pol["diagnostics"]) > 1 else None))

agents = []
def add_agent(path, label, verification=None):
    if path.exists():
        a = json.loads(path.read_text(encoding="utf-8"))
        ver = verification.read_text(encoding="utf-8") if verification and verification.exists() else None
        agents.append(dict(label=label, mode=a.get("mode"), model=a.get("model"), usage=a.get("usage"),
                           text=a.get("assistant_text", []), transcript=a.get("tool_transcript", []),
                           best=a.get("best_measured_result") or a.get("best_measured_trial"),
                           cost=a.get("estimated_cost_usd_list_price"), verification=ver))
for p in sorted(R.glob("agent_v2_live*.json")):
    add_agent(p, f"v2 LIVE Claude run (claude-opus-5-5) - {p.stem.replace('agent_v2_live_', '')}",
              R / f"{p.stem}_verification.txt")
add_agent(ROOT / "claude_run.json", "v1 live Claude run (claude-opus-5-5, recorded before this revision)")
for p in sorted(R.glob("agent_v2_offline_seed*.json")):
    add_agent(p, f"v2 offline scripted policy (NOT Claude) - {p.stem.split('_')[-1]}")
for p in sorted(R.glob("agent_v2_v1control_seed*.json")):
    add_agent(p, f"v1-style offline control (NOT Claude) - {p.stem.split('_')[-1]}")

figs = {k: img(R / "figures" / f"{k}.png") for k in ("v2_scores", "v2_paired", "v2_prediction", "v2_drift_example")
        if (R / "figures" / f"{k}.png").exists()}

DATA = json.dumps(dict(summary=summary, rows=rows, logs=logs, agents=agents), separators=(",", ":"), default=str)

HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LithoGuard v2 | Experiment explorer</title>
<style>
.viz-root{color-scheme:light;--surface-0:#f4f5f6;--surface-1:#ffffff;--border:#dcdfe3;--text-primary:#191919;--text-secondary:#5c5c5c;
 --grid:#e8e8e8;--v2:#257de0;--v1:#f47230;--base:#8c8c8c;--base2:#b5b5b5;--accent-bg:#eaf2fc;--warn-bg:#fff6e5}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-0:#111213;--surface-1:#191919;
 --border:#333;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2c2c2c;--v2:#338ced;--v1:#e76624;--base:#8a8a8a;--base2:#5e5e5e;--accent-bg:#14243a;--warn-bg:#2d2412}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#111213;--surface-1:#191919;--border:#333;--text-primary:#efefef;--text-secondary:#9c9c9c;
 --grid:#2c2c2c;--v2:#338ced;--v1:#e76624;--base:#8a8a8a;--base2:#5e5e5e;--accent-bg:#14243a;--warn-bg:#2d2412}
*{box-sizing:border-box}body{margin:0}
.viz-root{background:var(--surface-0);color:var(--text-primary);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;min-height:100vh}
main{max-width:1120px;margin:auto;padding:28px 20px 60px}
header{display:flex;justify-content:space-between;gap:20px;align-items:flex-end;border-bottom:1px solid var(--border);padding-bottom:18px;margin-bottom:18px}
h1{font:700 34px/1.1 Georgia,serif;margin:6px 0}h2{font-size:18px;margin:0 0 12px}h3{font-size:15px;margin:14px 0 6px}
.eyebrow{font-size:12px;letter-spacing:.08em;color:var(--text-secondary)}
.banner{background:var(--warn-bg);border:1px solid var(--border);border-radius:8px;padding:10px 14px;font-size:13.5px;margin-bottom:18px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:18px 20px;margin-bottom:16px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:820px){.grid2{grid-template-columns:1fr}header{flex-direction:column;align-items:flex-start}}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}
.tabs button,.btn{font:inherit;font-size:13px;padding:6px 11px;border-radius:999px;border:1px solid var(--border);background:var(--surface-1);color:var(--text-primary);cursor:pointer}
.tabs button[aria-pressed="true"]{background:var(--text-primary);color:var(--surface-1);border-color:var(--text-primary)}
select{font:inherit;font-size:13px;padding:6px 8px;border-radius:6px;border:1px solid var(--border);background:var(--surface-1);color:var(--text-primary);max-width:100%}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:6px 6px;border-bottom:1px solid var(--grid)}
th{color:var(--text-secondary);font-weight:600}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.sub{font-size:12.5px;color:var(--text-secondary)}.kpis{display:flex;gap:26px;flex-wrap:wrap;margin:6px 0 4px}
.kpi .v{font-size:28px;font-weight:700;font-variant-numeric:tabular-nums}.kpi .l{font-size:12px;color:var(--text-secondary)}
svg text{fill:var(--text-secondary);font-size:11.5px}svg .lbl{fill:var(--text-primary)}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);border-radius:6px;padding:7px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.15);display:none;max-width:300px;z-index:9}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12.5px;color:var(--text-secondary);margin-top:6px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
img{max-width:100%;display:block;border-radius:6px}
.step{border-left:3px solid var(--border);padding:4px 0 6px 12px;margin:6px 0}.step.err{border-color:var(--v1)}.step b{font-family:ui-monospace,Consolas,monospace;font-size:12.5px}
pre{white-space:pre-wrap;font:12px/1.45 ui-monospace,Consolas,monospace;margin:4px 0;color:var(--text-secondary)}
.pill{display:inline-block;font-size:11.5px;padding:1px 8px;border-radius:999px;border:1px solid var(--border);margin-left:6px}
footer{font-size:12.5px;color:var(--text-secondary);margin-top:24px}a{color:var(--v2)}
</style></head><body><div class="viz-root"><main>
<header><div><div class="eyebrow">MICROSCOPY HACKATHON 3 · CHALLENGE 3.21 · TWINLITHO</div><h1>LithoGuard v2</h1>
<div>Calibrate, quantify uncertainty, forecast drift - then plan the electron dose.</div></div>
<button class="btn" id="theme">Toggle dark / light</button></header>
<div class="banner"><b>Simulation only.</b> All numbers are measured on a synthetic digital twin (TwinLitho, MIT). No physical exposure, microscope or instrument data. Hidden process parameters are used only by the evaluator to score developed patterns.</div>

<section class="card"><h2>Benchmark by scenario family</h2>
<div class="tabs" id="famtabs" role="group" aria-label="Scenario family"></div>
<div class="kpis" id="kpis"></div>
<div id="chart"></div>
<div class="legend"><span><i style="background:var(--v2)"></i>LithoGuard v2 methods</span><span><i style="background:var(--v1)"></i>LithoGuard v1 adaptive (previous best)</span><span><i style="background:var(--base)"></i>other baselines &amp; ablations</span><span>bar = 95% cluster-bootstrap CI over hidden processes</span></div>
<p><button class="btn" id="tblbtn">Show table view</button></p><div id="tbl" hidden></div></section>

<div class="grid2">
<section class="card"><h2>Paired comparison vs v1 adaptive</h2><div id="paired"></div>
<p class="sub">Same layouts, same simulated diagnostic observations. W/L = per-case wins/losses; p = Wilcoxon signed-rank (cases are clustered within hidden processes, so treat p as indicative; the CI resamples processes).</p></section>
<section class="card"><h2>Uncertainty quality</h2><div id="uq"></div>
<p class="sub">Brier score on edge-band pixels (lower is better). Error recall: share of pixels where the planner's own twin mis-predicts development that the risk map flags as uncertain. Flagged area: share of the field marked uncertain. IoU prediction error: |predicted - measured|, prediction made without ground truth.</p></section>
</div>

<section class="card"><h2>Case explorer: what the autonomous policy saw and decided</h2>
<select id="casesel" aria-label="Case"></select><div class="grid2" style="margin-top:12px"><div id="caseparams"></div><div id="casedec"></div></div></section>

<section class="card"><h2>Figures</h2><div id="figs"></div></section>

<section class="card"><h2>Agent runs</h2><select id="agentsel" aria-label="Agent run"></select><div id="agent"></div></section>

<footer>Research prototype; AI-assisted implementation (Claude Code), reviewed and run by the team. Upstream simulator <a href="https://github.com/KenanElibol/TwinLitho">TwinLitho (MIT)</a>. Generated by make_dashboard_v2.py from results_v2/.</footer>
</main><div id="tip" role="tooltip"></div></div>
<script>
const D=__DATA__, FIGS=__FIGS__;
const $=s=>document.querySelector(s), fmt=(v,d=3)=>v==null||Number.isNaN(v)?'–':Number(v).toFixed(d);
const fams=[...new Set(D.summary.methods.map(r=>r.family))];
const tip=$('#tip');function showTip(e,h){tip.innerHTML=h;tip.style.display='block';const x=Math.min(e.clientX+14,innerWidth-310);tip.style.left=x+'px';tip.style.top=(e.clientY+14)+'px'}function hideTip(){tip.style.display='none'}
$('#theme').onclick=()=>{const r=document.documentElement;const dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;r.dataset.theme=dark?'light':'dark'};
function colorOf(m){return m.startsWith('v2')?'var(--v2)':m==='LithoGuard v1 adaptive'?'var(--v1)':m.startsWith('ablation')||m.startsWith('control')?'var(--base)':'var(--base2)'}
let fam=fams[fams.length-1];
function tabs(){$('#famtabs').innerHTML='';for(const f of fams){const b=document.createElement('button');b.textContent=f;b.setAttribute('aria-pressed',f===fam);b.onclick=()=>{fam=f;render()};$('#famtabs').append(b)}}
function chart(){const rs=D.summary.methods.filter(r=>r.family===fam).sort((a,b)=>b.IoU-a.IoU);const W=Math.min($('#chart').clientWidth||900,1060),L=250,Rm=60,row=30,H=rs.length*row+34;
 const x=v=>L+v*(W-L-Rm);let s=`<svg width="${W}" height="${H}" role="img" aria-label="Mean IoU by method for ${fam}">`;
 for(let t=0;t<=1.001;t+=.2){s+=`<line x1="${x(t)}" x2="${x(t)}" y1="4" y2="${H-24}" stroke="var(--grid)"/><text x="${x(t)}" y="${H-8}" text-anchor="middle">${t.toFixed(1)}</text>`}
 rs.forEach((r,i)=>{const y=14+i*row,c=colorOf(r.method);s+=`<text class="lbl" x="${L-10}" y="${y+4}" text-anchor="end">${r.method}</text>`+
 `<line x1="${x(r.IoU_ci95[0])}" x2="${x(r.IoU_ci95[1])}" y1="${y}" y2="${y}" stroke="${c}" stroke-width="2" stroke-linecap="round"/>`+
 `<circle cx="${x(r.IoU)}" cy="${y}" r="5.5" fill="${c}" stroke="var(--surface-1)" stroke-width="2"/>`+
 `<text class="lbl" x="${x(r.IoU_ci95[1])+8}" y="${y+4}">${fmt(r.IoU)}</text>`+
 `<rect x="0" y="${y-row/2}" width="${W}" height="${row}" fill="transparent" data-i="${i}"/>`});
 s+='</svg>';$('#chart').innerHTML=s;
 $('#chart').querySelectorAll('rect[data-i]').forEach(el=>{const r=rs[+el.dataset.i];el.onmousemove=e=>showTip(e,`<b>${r.method}</b><br>IoU ${fmt(r.IoU)} [${fmt(r.IoU_ci95[0])}, ${fmt(r.IoU_ci95[1])}]<br>Dice ${fmt(r.Dice)} · edge error ${fmt(r.edge_nm,2)} nm<br>mean dose ${fmt(r.mean_dose)} · ${fmt(r.ms,0)} ms/case<br>diagnostics used: ${r.diagnostics} · n=${r.n_cases} cases / ${r.n_truths} processes`);el.onmouseleave=hideTip});
 $('#tbl').innerHTML='<table><thead><tr><th>Method</th><th class="n">IoU</th><th class="n">95% CI</th><th class="n">Dice</th><th class="n">Edge nm</th><th class="n">Dose</th><th class="n">Diag.</th><th class="n">n</th></tr></thead><tbody>'+rs.map(r=>`<tr><td>${r.method}</td><td class="n">${fmt(r.IoU)}</td><td class="n">${fmt(r.IoU_ci95[0])}–${fmt(r.IoU_ci95[1])}</td><td class="n">${fmt(r.Dice)}</td><td class="n">${fmt(r.edge_nm,2)}</td><td class="n">${fmt(r.mean_dose)}</td><td class="n">${r.diagnostics}</td><td class="n">${r.n_cases}</td></tr>`).join('')+'</tbody></table>';
 const g=m=>rs.find(r=>r.method===m);const a=g('v2 autonomous (2 diag)'),b=g('LithoGuard v1 adaptive'),o=g('Open-loop physics');
 $('#kpis').innerHTML=[[a,'v2 autonomous mean IoU'],[b,'v1 adaptive mean IoU'],[o,'organizer open-loop physics']].filter(x=>x[0]).map(([r,l])=>`<div class="kpi"><div class="v">${fmt(r.IoU)}</div><div class="l">${l}</div></div>`).join('')}
function paired(){const ps=D.summary.paired_vs_v1.filter(r=>r.family===fam&&!r.method.startsWith('Open-loop')&&!r.method.startsWith('Calibrated'));
 $('#paired').innerHTML='<table><thead><tr><th>Method</th><th class="n">ΔIoU</th><th class="n">95% CI</th><th class="n">W/L/T</th><th class="n">p</th></tr></thead><tbody>'+ps.map(r=>`<tr><td>${r.method}</td><td class="n">${r.mean_delta_IoU>=0?'+':''}${fmt(r.mean_delta_IoU)}</td><td class="n">${fmt(r.ci95[0])} to ${fmt(r.ci95[1])}</td><td class="n">${r.wins}/${r.losses}/${r.ties}</td><td class="n">${r.wilcoxon_p==null?'–':r.wilcoxon_p<1e-3?'<0.001':fmt(r.wilcoxon_p)}</td></tr>`).join('')+'</tbody></table>'}
function uq(){const u=D.summary.uq.find(r=>r.family===fam);if(!u){$('#uq').innerHTML='';return}
 const R=[['Brier (edge band)','brier_band',4],['Error recall','error_recall',2],['Flagged area','flagged_fraction',3],['IoU prediction |error|','iou_prediction_mae',3],['IoU over-confidence (mean pred − meas.)','iou_overconfidence',3]];
 $('#uq').innerHTML='<table><thead><tr><th>Metric</th><th class="n">v1 scenario map</th><th class="n">v2 predictive</th></tr></thead><tbody>'+R.map(([l,k,d])=>`<tr><td>${l}</td><td class="n">${fmt(u['v1_'+k],d)}</td><td class="n">${fmt(u['v2_'+k],d)}</td></tr>`).join('')+`</tbody></table><p class="sub">n = ${u.n} cases.</p>`}
function cases(){const ls=D.logs.filter(l=>l.family===fam);$('#casesel').innerHTML=ls.map((l,i)=>`<option value="${i}">${l.truth} · ${l.geometry} seed ${l.seed}</option>`).join('');$('#casesel').onchange=()=>caseView(ls[+$('#casesel').value]);caseView(ls[0])}
function caseView(l){if(!l)return;const t=l.truth_params;const rs=D.rows.filter(r=>r.family===l.family&&r.truth===l.truth&&r.geometry===l.geometry&&r.seed==l.seed).sort((a,b)=>b.IoU-a.IoU);
 const P=[['dx (px)','dx'],['dy (px)','dy'],['gain','gain'],['core (nm)','core'],['halo fraction','fraction']];
 $('#caseparams').innerHTML='<h3>Process: hidden truth vs estimates (t = 0)</h3><table><thead><tr><th>Parameter</th><th class="n">Truth</th><th class="n">v1 estimate</th><th class="n">v2 estimate</th></tr></thead><tbody>'+P.map(([n,k])=>`<tr><td>${n}</td><td class="n">${fmt(t[k])}</td><td class="n">${l.v1[k]==null?'not fitted':fmt(l.v1[k])}</td><td class="n">${fmt(l.v2[k])}</td></tr>`).join('')+
 `</tbody></table><p class="sub">${t.vx!=null?`True drift velocity (${fmt(t.vx,2)}, ${fmt(t.vy,2)}) px/step - hidden from the planner. `:''}Noise σ: true ${fmt(t.noise)}, model-free estimate ${fmt(l.v2.noise_sigma_modelfree)}, fit residual ${fmt(l.v2.noise_sigma)} (misfit ratio ${fmt(l.v2.misfit_ratio,2)}).</p>`;
 const dt=l.drift_test;$('#casedec').innerHTML='<h3>Policy decisions</h3><table><tbody>'+
 `<tr><td>Second coupon (D-optimal)</td><td>${l.second_coupon}</td></tr>`+(dt?`<tr><td>Drift change Δ (px)</td><td>${dt.delta.map(v=>fmt(v,2)).join(', ')}</td></tr><tr><td>z-scores</td><td>${dt.z.map(v=>fmt(v,1)).join(', ')} → ${dt.drifting?'<b>drifting: extrapolate</b>':'static: joint fit'}</td></tr>`:'')+
 `<tr><td>Predicted drift at write</td><td>${l.predicted_drift.map(v=>fmt(v,2)).join(', ')} ± ${l.drift_sigma.map(v=>fmt(v,2)).join(', ')}</td></tr>`+
 Object.entries(l.candidates).map(([k,v])=>`<tr><td>Candidate "${k}" predicted IoU</td><td>${fmt(v.expected_iou)} (worst ${fmt(v.worst_iou)})${k===l.choice?' <span class="pill">chosen</span>':''}</td></tr>`).join('')+'</tbody></table>'+
 '<h3>Measured IoU for this case</h3><table><tbody>'+rs.map(r=>`<tr><td>${r.method}</td><td class="n">${fmt(r.IoU)}</td></tr>`).join('')+'</tbody></table>'}
function figs(){const cap={v2_scores:'Mean IoU with 95% CI per scenario family.',v2_paired:'Paired IoU change versus v1 adaptive (symmetric-log axis).',v2_prediction:'Predicted vs measured IoU: can the twin assess its own plan?',v2_drift_example:'Drifting-beam example (lines): developed patterns; right: v2 uncertainty 4p(1-p), where p is the ensemble probability of development.'};
 $('#figs').innerHTML=Object.entries(FIGS).map(([k,v])=>`<figure style="margin:0 0 18px"><img src="${v}" alt="${cap[k]}"><figcaption class="sub">${cap[k]}</figcaption></figure>`).join('')}
function agents(){$('#agentsel').innerHTML=D.agents.map((a,i)=>`<option value="${i}">${a.label}</option>`).join('');$('#agentsel').onchange=()=>agentView(D.agents[+$('#agentsel').value]);agentView(D.agents[0])}
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function agentView(a){if(!a){$('#agent').innerHTML='<p class="sub">No agent runs found.</p>';return}const tok=(a.usage||[]).reduce((s,u)=>[s[0]+u.input_tokens,s[1]+u.output_tokens],[0,0]);
 $('#agent').innerHTML=`<p class="sub">Mode: <b>${a.mode}</b>${a.model?' · model '+a.model:''}${a.usage?` · ${a.usage.length} API calls · ${tok[0]} input / ${tok[1]} output tokens`:''}${a.cost!=null?` · ≈ $${a.cost} at list price`:''}</p>`+
 (a.text&&a.text.length?'<h3>Assistant text</h3>'+a.text.map(t=>`<pre>${esc(t)}</pre>`).join(''):'')+'<h3>Tool transcript</h3>'+
 a.transcript.map(s=>`<div class="step ${s.result&&s.result.error?'err':''}"><b>${s.tool}</b> <span class="sub">${esc(JSON.stringify(s.input))}</span><pre>${esc(JSON.stringify(s.result,null,0)).slice(0,700)}</pre></div>`).join('')+
 `<p class="sub">Best measured (simulated twin, not physical): ${esc(JSON.stringify(a.best))}</p>`+
 (a.verification?`<h3>Independent verification (deterministic replay + evaluator-side check)</h3><p class="sub">Items under "COUNTERFACTUAL" are evaluator-side scores of plans the agent did <b>not</b> write; they were hidden from Claude and are not trials.</p><pre>${esc(a.verification)}</pre>`:'')}
$('#tblbtn').onclick=()=>{const t=$('#tbl');t.hidden=!t.hidden;$('#tblbtn').textContent=t.hidden?'Show table view':'Hide table view'};
function render(){tabs();chart();paired();uq();cases()}
addEventListener('resize',chart);render();figs();agents();
</script></body></html>"""

out = ROOT / "LithoGuard_Explorer_v2.html"
out.write_text(HTML.replace("__DATA__", DATA).replace("__FIGS__", json.dumps(figs)), encoding="utf-8")
print("wrote", out, f"{out.stat().st_size / 1e6:.2f} MB")
