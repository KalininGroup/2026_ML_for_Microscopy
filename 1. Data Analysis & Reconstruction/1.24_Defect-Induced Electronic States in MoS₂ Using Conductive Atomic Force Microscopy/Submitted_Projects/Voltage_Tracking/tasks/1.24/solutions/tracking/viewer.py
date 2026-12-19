"""Standalone first-field summary. No remote assets."""
import csv, json
from pathlib import Path
with open('iv.csv') as f:
    data={}
    for r in csv.DictReader(f):
        track=data.setdefault(r['channel'],{}).setdefault(r['track'],[])
        def num(key):
            return float(r[key]) if r[key] else None
        track.append([num('V'),num('disk_mean'),num('background_mean'),num('disk_half_range'),
                      num('background_half_range'),num('contrast_mean'),num('contrast_half_range'),r['status']])
scores={}
with open('scores.csv') as f:
    for r in csv.DictReader(f):
        if r['track']!='both' or r['support'] not in ('matched','full_raw'):continue
        row=scores.setdefault(r['channel'],{}).setdefault(r['support'],{})
        row.update(accepted=int(r['accepted']),n=int(r['n']),auto=float(r['mae']))
        row[r['control']]=float(r['control_mae'])
page=r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>First field · repeatability and current</title>
<style>
:root{color-scheme:light dark;--ink:var(--foreground,CanvasText);--quiet:var(--muted-foreground,#78828b);--rule:var(--border,#91999e55);--blue:var(--chart-1,#348bd2);--orange:var(--chart-2,#de8542)}
body{margin:0;color:var(--ink);font:14px/1.45 var(--font-sans,system-ui)}
*{box-sizing:border-box} .bar{background:var(--rule);height:8px;border-radius:4px} .bar i{display:block;height:100%;border-radius:4px;background:var(--quiet)}
.grid{display:grid;grid-template-columns:106px 1fr 78px;align-items:center;gap:7px 10px;margin:12px 0}
.flex{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
select{max-width:100%;font:inherit;border:1px solid var(--rule);border-radius:6px;padding:4px;color:inherit;background:var(--background,Canvas)}
b{font-weight:600}small,.muted{color:var(--quiet);font-size:12px}
.num{font:13px var(--font-mono,monospace);text-align:right}
hr{margin:16px 0;border:none;border-top:1px solid var(--rule)}
svg{display:block;width:100%;height:218px;overflow:visible}
input{width:100%;margin:0;accent-color:var(--blue)}
#values{font-variant-numeric:tabular-nums;min-height:44px;font-size:13px}
</style></head>
<body>
<div class="flex"><select id="ch" aria-label="Pass"><option value="trace">Trace</option><option value="return_fixed">Return at trace positions</option><option value="return_refit">Return refit</option></select>
<select id="scope" aria-label="Support"><option value="full_raw">All links · raw fallback</option><option value="matched">Matched links only</option></select></div>
<div class="grid" id="bars"></div>
<div class="muted" id="coverage"></div>
<hr>
<div class="flex"><select id="site" aria-label="Spatial track"></select>
<select id="scale" aria-label="Current scale"><option value="log">Asinh scale</option><option value="linear">Linear scale</option></select>
<span><span style="color:var(--blue)">● Site</span> &nbsp;<span style="color:var(--orange)">● Background</span></span></div>
<svg id="plot" role="img" aria-label="Site and annulus currents by voltage. Bars show repeat ranges."></svg>
<div style="padding:0 12px 0 52px"><input id="volts" type="range" min="0" max="40" value="38" aria-label="Voltage setting"></div>
<div id="values"></div>
<div class="muted">Asinh compresses large currents near the extremes. Bars span both readings. Gaps have no paired estimate. Spatial matches do not establish physical continuity.</div>
<script>
const data=DATA, scores=SCORES;
const $=s=>document.getElementById(s);
function setup(){
 const sets=data[$('ch').value];
 $('site').innerHTML=Object.entries(sets).map(([k,a])=>'<option value="'+k+'">Track '+k+' · '+a.filter(r=>r[1]!=null).length+' pairs</option>').join('');
 $('site').value='1'; draw();
}
function draw(){
 const ch=$('ch').value,sc=$('scope').value,r=scores[ch][sc];
 const max=Math.max(r.auto,r.assignment,r.raw,r.local);
 $('bars').innerHTML=[['auto','Automatic'],['assignment','Assignment'],['raw','Raw'],['local','Local']].map(([key,title])=>'<span>'+title+'</span><div class="bar"><i style="width:'+100*r[key]/max+'%;'+(key==='auto'?'background:var(--blue)':'')+'"></i></div><span class="num">'+r[key].toFixed(6)+'</span>').join('');
 $('coverage').textContent='Mean absolute repeat difference in nA · '+r.accepted+' observed'+(sc==='full_raw'?' + '+(82-r.accepted)+' raw replacements':' of 82 reference links');
 const rows=data[ch][$('site').value].slice().reverse();
 const width=$('plot').clientWidth, x=i=>52+(width-64)*i/40, f=$('scale').value==='log'?a=>Math.asinh(a/.01):a=>a;
 const nums=rows.filter(v=>v[1]!=null).flatMap(v=>[v[1]-v[3],v[1]+v[3],v[2]-v[4],v[2]+v[4]]);
 let lo=Math.min(0,...nums),hi=Math.max(0,...nums),y=v=>180-150*(f(v)-f(lo))/(f(hi)-f(lo));
 const idx=+$('volts').value;
 let s='<g font-size="11" fill="currentColor"><text x="4" y="16">nA</text>';
 const ticks=$('scale').value==='log'?[-1,-.1,-.05,0,.01,.1,1,5,10]:Array.from({length:5},(_,i)=>lo+i*(hi-lo)/4);
 let prev=1000;
 for(const v of ticks){
   if(v<lo||v>hi||prev-y(v)<14)continue;
   prev=y(v);
   s+='<path stroke="var(--rule)" d="M52 '+y(v)+' H'+x(40)+'"/><text x="45" y="'+(y(v)+4)+'" text-anchor="end">'+Number(v.toPrecision(2))+'</text>';
 }
 for(let i=0;i<=40;i+=width<460?10:5)s+='<text x="'+x(i)+'" y="203" text-anchor="middle">'+rows[i][0]+'</text>';
 s+='<text x="10" y="203">V</text><path stroke="currentColor" opacity=".45" stroke-dasharray="3 3" d="M'+x(idx)+' 23 V186"/></g>';
 for(const j of [2,1]){
   let d='',marks='',pen=false;
   rows.forEach((v,i)=>{
     if(v[j]==null){pen=false;return}
     const pos=x(i),a=v[j],h=v[j+2];
     d+=(pen?'L':'M')+pos+' '+y(a);pen=true;
     marks+='<path stroke-width="1.3" d="M'+pos+' '+y(a-h)+' V'+y(a+h)+'"/><circle cx="'+pos+'" cy="'+y(a)+'" r="2.4"/>';
   });
   const color=j===1?'var(--blue)':'var(--orange)';
   s+='<g stroke="'+color+'" fill="'+color+'"><path stroke-width="1.8" fill="none" d="'+d+'"/>'+marks+'</g>';
 }
 $('plot').innerHTML=s;
 const v=rows[idx];
 $('values').innerHTML='<b>'+v[0].toFixed(1)+' V</b> · '+(v[1]==null?'Gap ('+v[7].replace('_',' ')+')':'Site '+v[1].toFixed(5)+' · Background '+v[2].toFixed(5)+'<br>Contrast '+v[5].toFixed(5)+' ± '+v[6].toFixed(5)+' nA (half-range)');
}
$('ch').onchange=setup;
for(const el of ['site','scope','scale','volts'])$(el).oninput=draw;
$('site').onchange=()=>{const rows=data[$('ch').value][$('site').value];$('volts').value=40-rows.findIndex(r=>r[1]!=null);draw()};
window.addEventListener('resize',draw);setup()
</script></body></html>"""
Path('evidence.html').write_text(page.replace('DATA',json.dumps(data,separators=(',',':'))).replace('SCORES',json.dumps(scores)))
