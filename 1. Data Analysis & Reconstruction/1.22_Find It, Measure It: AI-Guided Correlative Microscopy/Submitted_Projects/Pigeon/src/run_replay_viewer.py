#!/usr/bin/env python3
"""Build a local, offline step-through viewer of a verified historical replay."""
from __future__ import annotations
import argparse
import base64
import json
from pathlib import Path
from afmflow.adaptive_replay import digest, read_csv, read_run, replay


def verify_run(plan_dir, replay_dir):
    """Recompute the fixed policy and verify recorded evidence, events and totals."""
    plan, audit, hashes = read_run(plan_dir)
    folder = Path(replay_dir)
    manifest = json.loads((folder / 'adaptive_manifest.json').read_text())
    if manifest.get('input_sha256') != hashes:
        raise ValueError('Replay inputs differ from the frozen plan/reveal')
    events, outcomes, stats = replay(plan, audit, **{k: manifest[k] for k in ('credits','eds_cost','afm_cost')})
    for key, value in stats.items():
        if manifest.get(key) != value:
            raise ValueError(f'Replay statistic mismatch: {key}')
    for name, rows in [('event_log.csv', events), ('roi_outcomes.csv', outcomes)]:
        file = folder / name
        if manifest.get('output_sha256', {}).get(name) != digest(file):
            raise ValueError(f'Replay checksum mismatch: {name}')
        if read_csv(file) != [{k: str(v) for k,v in row.items()} for row in rows]:
            raise ValueError(f'Replayed policy does not reproduce: {name}')
    image = Path(plan_dir) / 'request_plan.png'
    data = {'events':events, 'outcomes':outcomes, 'stats':stats,
            'plan':[{'priority':int(r['priority']), 'category':r['category'], 'x':int(r['x_eds_pixel']), 'y':int(r['y_eds_pixel'])} for r in plan],
            'checksum':hashes['request_plan.csv'], 'eds_cost':manifest['eds_cost'], 'afm_cost':manifest['afm_cost'],
            'image': 'data:image/png;base64,' + base64.b64encode(image.read_bytes()).decode('ascii') if image.is_file() else ''}
    return data


HTML = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Pigeon | Adaptive replay</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f7;color:#173447;font:16px system-ui,sans-serif}header{background:#15384b;color:white;padding:22px max(24px,calc((100vw - 1200px)/2))}h1{font-size:30px;margin:0}header p{margin:7px 0 0;color:#d4e4e9}main{max-width:1200px;margin:22px auto;padding:0 20px}section{background:white;border:1px solid #d6e0e5;border-radius:12px;padding:20px;margin:16px 0}h2{font-size:21px;margin:0 0 14px}p{line-height:1.55}.warning{background:#fff5e0;border-left:4px solid #b77b22;padding:12px 16px;line-height:1.5}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.metric{border:1px solid #d6e0e5;border-radius:8px;padding:12px;color:#516674}.metric b{display:block;color:#126f73;font-size:30px}button{background:#126f73;color:white;padding:12px 18px;font:inherit;font-weight:600;border:0;border-radius:6px;cursor:pointer}button:disabled{opacity:.5;cursor:default}button.secondary{background:#e8eff2;color:#173447}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center}progress{width:100%;height:18px;accent-color:#126f73}.table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:10px;border-bottom:1px solid #d6e0e5;vertical-align:top}th{color:#516674}tr.active{background:#e0f0ef}img{width:100%;height:auto}small{color:#516674;overflow-wrap:anywhere}#next{font-weight:600;font-size:19px}#detail{min-height:48px} @media(max-width:700px){.grid{grid-template-columns:1fr 1fr}}
</style></head><body><header><h1>PIGEON · Adaptive evidence replay</h1><p>Quantum Design FusionScope challenge | Team Pigeon | Brass research preview</p></header><main>
<div class="warning"><strong>Historical evidence only.</strong> No microscope connection, stage moves or new acquisitions. Fixed candidate order; conditional follow-up only. Registration and stage units remain provisional. Credits are illustrative, not time or dose.</div>
<section><h2>Action budget</h2><div class="grid"><div class="metric"><b id="remaining"></b>Credits left</div><div class="metric"><b id="spent"></b>Credits spent</div><div class="metric"><b id="eds"></b>EDS queries</div><div class="metric"><b id="afm"></b>AFM queries</div></div><p><progress id="progress"></progress></p><p id="costs"></p><h2 id="next" aria-live="polite"></h2><p id="detail" aria-live="polite"></p><div class="controls"><button id="advance">Reveal next historical result</button><button class="secondary" id="reset">Restart replay</button></div></section>
<section><h2>Frozen measurement plan</h2><img id="map" alt="Original frozen survey plan" hidden><div class="table"><table><thead><tr><th>ROI</th><th>Native pixel (x,y)</th><th>Category</th><th>Latest revealed evidence</th></tr></thead><tbody id="plan"></tbody></table></div></section>
<section><h2>Decision trace</h2><div class="table"><table><thead><tr><th>Step / ROI</th><th>Query</th><th>Outcome</th><th>Reason</th><th>Cost / remaining</th></tr></thead><tbody id="trace"></tbody></table></div><div id="summary" hidden><h2>Final interpretation</h2><p id="conclusion"></p><div class="table"><table><thead><tr><th>ROI</th><th>Final status</th><th>Next human action</th></tr></thead><tbody id="outcomes"></tbody></table></div></div></section>
<section><h2>Reproducibility and limitations</h2><p>Event log, output tables and input hashes were checked against the existing replay policy before this file was generated. The page displays precomputed historical outcomes sequentially; it does not rerank or execute the policy live. Unavailable joint audit evidence does not imply chemistry failed. The 31.45 nm screen is a coarse height-range criterion, not roughness. No independent prospective validation.</p><small id="sha"></small><p><small>Local research data: keep this file within the authorized team unless redistribution is permitted.</small></p></section></main>
<script type="application/json" id="data">__DATA__</script><script>
'use strict';const d=JSON.parse(document.getElementById('data').textContent);const $=id=>document.getElementById(id);let i=0;
function row(parent,values,active=false){const tr=document.createElement('tr');if(active)tr.className='active';for(const val of values){const td=document.createElement('td');td.textContent=String(val);tr.append(td)}$(parent).append(tr)}
function draw(){const visible=d.events.slice(0,i), next=d.events[i], last=visible.at(-1), remaining=last?last.remaining_credits:d.stats.credits;
$('remaining').textContent=remaining;$('spent').textContent=d.stats.credits-remaining;$('eds').textContent=visible.filter(e=>e.action==='EDS replay query').length;$('afm').textContent=visible.filter(e=>e.action==='AFM replay query').length;$('progress').max=d.stats.credits;$('progress').value=d.stats.credits-remaining;
$('next').textContent=next?`Next: ROI ${next.priority} · ${next.action} (${next.cost_credits} credits)`:'Replay complete';$('detail').textContent=last?`Last result: ROI ${last.priority} · ${last.outcome}. ${last.detail}`:'Start with the first historical EDS evidence query.';$('advance').disabled=!next;
$('plan').replaceChildren();for(const p of d.plan){const e=visible.filter(e=>e.priority===p.priority).at(-1);row('plan',[p.priority,`(${p.x}, ${p.y})`,p.category,e?e.outcome:'Not revealed'],next&&next.priority===p.priority)}
$('trace').replaceChildren();for(const e of visible)row('trace',[`${e.step} / ${e.priority}`,e.action,e.outcome,e.detail,`${e.cost_credits} / ${e.remaining_credits}`]);$('summary').hidden=!!next;$('outcomes').replaceChildren();if(!next){$('conclusion').textContent=`${d.stats.joint_hits_both} joint hits under both placements; ${d.stats.registration_sensitive} registration-sensitive candidate(s). ${d.stats.remaining} credits remain. No acquisition-efficiency claim.`;for(const r of d.outcomes)row('outcomes',[r.priority,r.status,r.next_human_action])}}
$('costs').textContent=`EDS query: ${d.eds_cost} credits · AFM query: ${d.afm_cost} credits · starting budget: ${d.stats.credits}`;$('sha').textContent='Frozen plan SHA-256: '+d.checksum;if(d.image){$('map').src=d.image;$('map').hidden=false}$('advance').onclick=()=>{if(i<d.events.length)i++;draw()};$('reset').onclick=()=>{i=0;draw()};draw();
</script></body></html>'''


def render(data):
    # Escape markup delimiters even inside the inert JSON script element.
    raw = json.dumps(data, ensure_ascii=True, allow_nan=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return HTML.replace('__DATA__', raw)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.suffix.lower() != '.html': p.error('Choose an .html output file')
    if a.out.exists(): p.error('Output exists; choose a fresh path')
    data=verify_run(a.plan,a.replay)
    with a.out.open('x',encoding='utf-8') as f: f.write(render(data))
    print(f"Verified {len(data['events'])} events and {len(data['outcomes'])} ROI outcomes")
    print('Saved:',a.out)

if __name__=='__main__': main()
