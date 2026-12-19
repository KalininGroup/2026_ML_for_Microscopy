#!/usr/bin/env python3
"""Local human-review GUI for Pigeon's existing measurement planners."""
from __future__ import annotations
import argparse, base64, csv, hashlib, json, secrets, subprocess, sys, uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

FIELDS = {
    'brass': ('Brass · Cu/Zn', {
        'cu_with_relief': 'Find Cu-higher contrast with notable relief',
        'cu_higher': 'Find Cu-higher contrast',
        'relief': 'Find high-relief regions',
        'uncertain_chemistry': 'Investigate uncertain chemistry'}),
    'polymer_fine': ('Polymer · fine field', {'mechanical_contrast': 'Investigate FIRE mechanical contrast'}),
    'polymer_broad': ('Polymer · broad field', {'mechanical_contrast': 'Investigate FIRE mechanical contrast'}),
    'wire_afm': ('Wire · correlated field', {'ta_signal_anomaly': 'Investigate elevated Ta signal'}),
    'wire_700um_survey': ('Wire · 700 µm overview', {'nb_sn_survey': 'Locate joint Nb/Sn signal for follow-up'}),
}
WARNINGS = {
    'brass': 'Same-specimen out-of-fold chemical scores are uncalibrated. Registration and stage units remain provisional. BSD variability is not AFM roughness.',
    'polymer_fine': 'FIRE response is not a calibrated modulus or polymer label. Scan-line texture can produce high gradients; review trace/retrace and topography before interpretation.',
    'polymer_broad': 'FIRE gradients may include topographic cross-talk. Registration is unverified; no correlated stage target is authorized.',
    'wire_afm': 'Sparse Ta signal may reflect counting fluctuations. Confirm with local spectra; scan-size metadata and SE-to-EDS registration remain unresolved.',
    'wire_700um_survey': 'No AFM in this field. Joint Nb/Sn intensity is not phase identity, stoichiometry or superconducting performance. Review coordinates before any follow-up.',
}

def validate(payload):
    if not isinstance(payload, dict) or set(payload) - {'field','goal','budget','exploration','reveal'}:
        raise ValueError('Invalid request object')
    f, g = payload.get('field'), payload.get('goal')
    if not isinstance(f,str) or f not in FIELDS or not isinstance(g,str) or g not in FIELDS[f][1]:
        raise ValueError('Choose a supported field and objective')
    b, e, r = payload.get('budget'), payload.get('exploration',0), payload.get('reveal',False)
    if type(b) is not int or not 1 <= b <= 20 or type(e) is not int or not 0 <= e <= b or type(r) is not bool:
        raise ValueError('Budget must be 1–20; exploration must be 0–budget')
    if f != 'brass' and e != 0:
        raise ValueError('Exploration setting is only supported for brass')
    if r and (f != 'brass' or g != 'cu_with_relief'):
        raise ValueError('Retrospective reveal only supports the joint brass objective')
    return f,g,b,e,r

def command(repo, root, baseline, brass_run, out, payload):
    f,g,b,e,r = validate(payload)
    if f == 'brass':
        args = [sys.executable,str(repo/'src/run_request_planner.py'),'--run',str(brass_run),'--out',str(out),'--request',g,'--budget',str(b),'--exploration',str(e)]
        if r: args.append('--reveal')
    else:
        args = [sys.executable,str(repo/'src/run_material_planner.py'),'--root',str(root),'--baseline',str(baseline),'--field',f,'--budget',str(b),'--out',str(out)]
    return args

def load_plan(out, payload):
    f,g,b,e,r = validate(payload)
    d = out if f=='brass' else out/f
    csvname, imgname, manname = ('request_plan.csv','request_plan.png','request_manifest.json') if f=='brass' else ('measurement_plan.csv','measurement_plan.png','manifest.json')
    m = json.loads((d/manname).read_text())
    p = d/csvname
    raw = p.read_bytes()
    expected = m.get('frozen_plan_sha256') if f=='brass' else m.get('plan_sha256')
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Plan checksum mismatch')
    if m.get('goal') != g or m.get('requested_budget') != b or (f!='brass' and m.get('field') != f):
        raise ValueError('Plan manifest does not match request')
    with p.open(newline='') as h: rows = list(csv.DictReader(h))
    if len(rows)>b: raise ValueError('Plan exceeds ROI budget')
    if f!='brass' and any(x.get('stage_commands_allowed','').lower()!='false' for x in rows):
        raise ValueError('Unexpected instrument execution flag')
    if f=='brass' and any('NO STAGE COMMAND' not in x.get('execution_status','') for x in rows):
        raise ValueError('Unexpected instrument execution flag')
    audit = None
    if r:
        am=json.loads((d/'reveal_manifest.json').read_text())
        if am.get('plan_sha256') != expected: raise ValueError('Reveal does not match frozen plan')
        with (d/'retrospective_reveal.csv').open(newline='') as h: audit=list(csv.DictReader(h))
    return {'field':f,'goal':g,'budget':b,'selected':len(rows),'unfilled':b-len(rows),
            'status':m.get('registration_gate',m['status']), 'warning':WARNINGS[f],
            'upstream_warning':m.get('warning',''), 'eligible_centers':m.get('eligible_centers'),
            'rows':rows,'audit':audit,'checksum':expected,'run_id':out.name,
            'image':'data:image/png;base64,'+base64.b64encode((d/imgname).read_bytes()).decode('ascii'),
            'csv':raw.decode('utf-8-sig')}

HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Pigeon | Measurement assistant</title>
<style>
:root{color-scheme:light;--ink:#172e3b;--muted:#526874;--teal:#086f74;--line:#d6e0e4;--bg:#f4f7f8}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}main{max-width:1450px;margin:auto;padding:28px 34px 60px}header{display:flex;align-items:center;gap:15px;margin-bottom:24px}.logo{background:var(--teal);color:white;padding:11px 15px;border-radius:12px;font-weight:800;letter-spacing:1px}h1{font-size:27px;margin:0}h2{font-size:18px;margin:0 0 12px}h3{font-size:15px;margin:0}.sub,.muted{color:var(--muted)}.shell{display:grid;grid-template-columns:310px minmax(0,1fr);gap:20px;align-items:start}.panel{background:white;border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:16px}label{display:block;font-weight:600;margin:16px 0 5px}select,input[type=number]{width:100%;padding:10px;border:1px solid #aebfc6;border-radius:6px;background:white;color:var(--ink);font:inherit}button{background:var(--teal);border:0;border-radius:7px;color:white;font:inherit;font-weight:650;padding:11px 16px;cursor:pointer}button:disabled{opacity:.55;cursor:wait}.wide{width:100%;margin-top:19px}.light{background:#e8f1f1;color:var(--teal)}.notice{border-left:4px solid #aa773b;background:#faf4eb;padding:11px 13px;margin:14px 0;font-size:14px}.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:15px 0}.kpi{padding:10px 12px;background:#f4f8f8;border-radius:7px}.kpi b{display:block;font-size:25px;color:var(--teal)}img{display:block;width:100%;height:auto}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}th{text-align:left;color:var(--muted);background:#f1f5f6}td,th{padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}td:nth-child(2){white-space:nowrap}details{margin-top:14px}summary{cursor:pointer;font-weight:600;color:var(--teal)}.fine{font-size:12px;overflow-wrap:anywhere}.error{white-space:pre-wrap;color:#9e3327}.row{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}a{color:var(--teal)}@media(max-width:850px){.shell{grid-template-columns:1fr}main{padding:18px}.kpis{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main><header><div class="logo">PIGEON</div><div><h1>Correlative measurement assistant</h1><div class="sub">Quantum Design FusionScope challenge · Team Pigeon · Local research preview</div></div></header>
<div class="shell"><aside class="panel"><h2>Measurement request</h2><label for="field">Specimen / field</label><select id="field"></select><label for="goal">Supported objective</label><select id="goal"></select><label for="budget">ROI visit budget (1–20)</label><input id="budget" type="number" min="1" max="20" value="5"><div id="brassSettings"><label for="explore">Reserved diagnostic visits</label><input id="explore" type="number" min="0" max="5" value="2"><div id="revealSettings"><label><input id="reveal" type="checkbox"> Reveal existing measured evidence after ranking</label><p class="fine muted">Retrospective audit only; does not change the frozen plan.</p></div></div><button id="run" class="wide">Generate measurement plan</button><div class="notice"><strong>Human review only.</strong> No microscope connection, stage moves or acquisition commands. ROI budget is not instrument time or dose.</div><p class="fine muted">This interface runs the existing Python planners on local data. Objectives are predefined; no unrestricted language model or cloud service.</p></aside>
<section><div class="panel"><div class="row"><h2 id="headline">Choose an objective</h2><button id="download" class="light" hidden>Download plan CSV</button></div><p id="status" role="status" aria-live="polite" class="muted">Generate a new plan to see evidence, ranked regions and recommended follow-up.</p><div id="result" hidden><div id="warning" class="notice"></div><div class="kpis" id="kpis"></div><img id="figure" alt="Native measurement maps with numbered proposed ROIs"><p class="fine muted">Native array indices only (zero-based column, row). Score colour is relative evidence, not calibrated probability.</p><h2>Recommended measurement sequence</h2><div class="scroll"><table id="planTable"></table></div><div id="auditBlock" hidden><h2 style="margin-top:22px">Retrospective reveal</h2><p class="notice">Only covered ROIs can be evaluated. Missing coverage is untested, not a miss. Joint hits refer to Cu-higher signal and coarse AFM height range, not measured roughness. No independent prospective validation.</p><div class="scroll"><table id="auditTable"></table></div></div><details><summary>Run provenance and full evidence</summary><p class="fine" id="prov"></p><div class="scroll"><table id="fullTable"></table></div></details></div></div><div class="panel"><h2>Interpretation safeguards</h2><p class="muted">Brass uses a same-specimen spatial OOF chemistry model and a BSD relief proxy. Polymer uses native FIRE gradients; wire uses native elemental signal ranks. These are different policies, not a transferred brass model. Cross-modal targeting remains blocked until registration and units are independently checked.</p></div></section></div></main>
<script>
const fields=__FIELDS__, token=__TOKEN__;const $=id=>document.getElementById(id);let last=null;
function option(sel,val,label){const o=document.createElement('option');o.value=val;o.textContent=label;sel.append(o)}
for(const [k,v] of Object.entries(fields))option($('field'),k,v[0]);
function settings(){const b=$('field').value==='brass';$('brassSettings').hidden=!b;$('revealSettings').hidden=!(b&&$('goal').value==='cu_with_relief');if($('revealSettings').hidden)$('reveal').checked=false;}
function changeField(){$('goal').replaceChildren();for(const [k,v] of Object.entries(fields[$('field').value][1]))option($('goal'),k,v);settings()}
$('field').addEventListener('change',changeField);$('goal').addEventListener('change',settings);$('budget').addEventListener('input',()=>{$('explore').max=$('budget').value;if(Number($('explore').value)>Number($('budget').value))$('explore').value=$('budget').value});changeField();
function table(id,headers,rows){const t=$(id);t.replaceChildren();let tr=document.createElement('tr');for(const h of headers){let th=document.createElement('th');th.textContent=h;tr.append(th)}let head=document.createElement('thead');head.append(tr);t.append(head);let body=document.createElement('tbody');for(const r of rows){let line=document.createElement('tr');for(const x of r){let c=document.createElement('td');c.textContent=x===null||x===undefined||x===''?'—':String(x);line.append(c)}body.append(line)}t.append(body)}
function fmt(x){return x===undefined||x===''?'—':Number.isFinite(Number(x))?Number(x).toFixed(3):x}
function kpi(label,value){let d=document.createElement('div');d.className='kpi';let b=document.createElement('b');b.textContent=value;d.append(b,document.createTextNode(label));$('kpis').append(d)}
function render(d){last=d;$('headline').textContent=fields[d.field][0]+' — '+fields[d.field][1][d.goal];$('status').textContent=d.status;$('warning').textContent=d.warning+' '+d.upstream_warning;$('kpis').replaceChildren();kpi('Proposed / requested',d.selected+' / '+d.budget);kpi('Eligible centers',d.eligible_centers??'—');kpi('Unfilled visits',d.unfilled);$('figure').src=d.image;let b=d.field==='brass';table('planTable',['Rank','Native (x, y)','Evidence / score','First measurement','Conditional follow-up'],d.rows.map(r=>[r.priority,b?`(${r.x_eds_pixel}, ${r.y_eds_pixel})`:`(${r.x_native_px}, ${r.y_native_px})`,b?`${r.category}; Cu score ${fmt(r.oof_cu_score_roi_median)}; relief percentile ${fmt(r.bsd_relief_percentile_roi_median)}; outside fraction ${fmt(r.outside_training_fraction)}`:`${r.supporting_channels}; score ${fmt(r.score)}`,r.first_measurement,r.conditional_followup]));let keys=Object.keys(d.rows[0]||{});table('fullTable',keys,d.rows.map(r=>keys.map(k=>r[k])));$('prov').textContent='Run: '+d.run_id+' | frozen plan SHA-256: '+d.checksum;$('auditBlock').hidden=!d.audit;if(d.audit){let a=['priority','evaluable','common_coverage','chemistry_resolved','relief_saved_nm','relief_offset_nm','joint_both'];table('auditTable',a,d.audit.map(r=>a.map(k=>r.evaluable==='False'&&['chemistry_resolved','relief_saved_nm','relief_offset_nm','joint_both'].includes(k)?'Untested':fmt(r[k]))))}$('result').hidden=false;$('download').hidden=false}
$('run').addEventListener('click',async()=>{let b=$('field').value==='brass';let p={field:$('field').value,goal:$('goal').value,budget:Number($('budget').value),exploration:b?Number($('explore').value):0,reveal:b&&!$('revealSettings').hidden&&$('reveal').checked};$('run').disabled=true;$('result').hidden=true;$('download').hidden=true;last=null;$('status').className='muted';$('status').textContent='Running the selected local planner…';try{let res=await fetch('/plan',{method:'POST',headers:{'Content-Type':'application/json','X-Pigeon-Token':token},body:JSON.stringify(p)});let d=await res.json();if(!res.ok)throw Error(d.error||'Planner failed');render(d)}catch(e){$('status').className='error';$('status').textContent=e.message}finally{$('run').disabled=false}});
$('download').addEventListener('click',()=>{if(!last)return;let a=document.createElement('a');let url=URL.createObjectURL(new Blob([last.csv],{type:'text/csv'}));a.href=url;a.download='pigeon_'+last.field+'_'+last.goal+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)});
</script></body></html>'''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--baseline',type=Path,default=Path('results/transfer_baseline'))
    p.add_argument('--brass-run',type=Path,default=Path('results/brass_preview_01'))
    p.add_argument('--out',type=Path,default=Path('results/assistant_runs'))
    p.add_argument('--port',type=int,default=8765)
    a=p.parse_args(); repo=Path(__file__).resolve().parents[1]
    root,baseline,brass_run,out=(x.resolve() for x in (a.root,a.baseline,a.brass_run,a.out))
    for path in (root,baseline,brass_run,repo/'src/run_request_planner.py',repo/'src/run_material_planner.py'):
        if not path.exists(): p.error(f'Missing prerequisite: {path}')
    out.mkdir(parents=True,exist_ok=True)
    token=secrets.token_urlsafe(32)
    html=HTML.replace('__FIELDS__',json.dumps(FIELDS,ensure_ascii=True)).replace('__TOKEN__',json.dumps(token)).encode()
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, typ):
            self.send_response(code);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def js(self,code,v): self.send(code,json.dumps(v,allow_nan=False).encode(),'application/json; charset=utf-8')
        def do_GET(self):
            if self.headers.get('Host') not in {f'127.0.0.1:{a.port}',f'localhost:{a.port}'}: return self.js(403,{'error':'Local host only'})
            if urlsplit(self.path).path=='/': return self.send(200,html,'text/html; charset=utf-8')
            return self.js(404,{'error':'Not found'})
        def do_POST(self):
            if self.path!='/plan': return self.js(404,{'error':'Not found'})
            if self.headers.get('Host') not in {f'127.0.0.1:{a.port}',f'localhost:{a.port}'} or self.headers.get('X-Pigeon-Token')!=token: return self.js(403,{'error':'Local session required'})
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=8192 or self.headers.get_content_type()!='application/json': raise ValueError('Invalid request body')
                payload=json.loads(self.rfile.read(n));validate(payload)
                dest=out/uuid.uuid4().hex
                proc=subprocess.run(command(repo,root,baseline,brass_run,dest,payload),cwd=repo,capture_output=True,text=True,timeout=180)
                if proc.returncode:
                    print(proc.stdout,proc.stderr,file=sys.stderr,flush=True)
                    return self.js(422,{'error':'Planner blocked or failed. Check terminal logs; no plan accepted.'})
                self.js(200,load_plan(dest,payload))
            except (ValueError,TypeError,KeyError,OSError,subprocess.TimeoutExpired) as exc:
                print(f'Planner request rejected: {exc}',file=sys.stderr,flush=True)
                self.js(422,{'error':'Invalid request or incomplete output; see terminal for details.'})
    with HTTPServer(('127.0.0.1',a.port),Handler) as server:
        print(f'Pigeon assistant: http://127.0.0.1:{a.port} (local only; Ctrl-C to stop)',flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass

if __name__=='__main__': main()
