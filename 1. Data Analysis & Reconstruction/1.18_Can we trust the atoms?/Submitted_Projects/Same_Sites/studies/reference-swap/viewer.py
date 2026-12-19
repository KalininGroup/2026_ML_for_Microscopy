"""Write a self-contained empirical coverage viewer from the audit CSV."""
import csv,json
from pathlib import Path
w=Path(__file__).parent
rows=list(csv.DictReader((w/'results/paired.csv').open(encoding='utf8')))
values=[[float(x[k])for k in ('image','cell','bound','within','A','B','placebo')] for x in rows]
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which reference? · Same Sites</title>
<style>
*{box-sizing:border-box}body{max-width:980px;margin:0 auto;padding:4vw 22px;background:#f6f5ee;color:#153640;font:17px/1.48 system-ui}
header{display:flex;justify-content:space-between;font:600 14px monospace;letter-spacing:1px;color:#24545b;border-bottom:1px solid #abbeba;padding-bottom:15px}
h1{font:normal clamp(32px,5vw,56px)/1.07 Georgia;letter-spacing:-.7px;margin:32px 0 16px}
h2{font:normal 28px Georgia}p{max-width:79ch}section{padding:24px;background:white;border-radius:12px;border:1px solid #c9d8d6}
.controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:26px 0 20px}
button,select{background:white;border:1px solid #66898a;border-radius:6px;padding:8px;font:inherit;color:#15454a}
button{background:#124d51;color:white;cursor:pointer}input{accent-color:#007667;width:min(180px,55vw)}
.row{display:grid;grid-template-columns:170px 1fr 78px;align-items:center;gap:13px;margin:12px 0}
.track{background:#e4eeeb;position:relative;height:34px;border-radius:3px;overflow:hidden}
.track:after{content:'';position:absolute;top:0;left:90%;height:100%;border-left:2px dashed #172928}
.bar{background:#13877a;height:100%}.row:first-child .bar{background:#e1af55}
.b{text-align:right;font-size:21px;font-weight:650;font-variant-numeric:tabular-nums}
small,footer{font-size:14px;color:#405f62}footer{margin-top:24px;border-top:1px solid #aebebe;padding-top:12px}
a{color:#006657}table{border-collapse:collapse;width:100%;font-size:16px}td,th{border-bottom:1px solid #cededb;padding:10px 0;text-align:right}td:first-child,th:first-child{text-align:left}
@media(max-width:600px){body{font-size:15px;padding:20px 12px}.row{grid-template-columns:1fr 60px;gap:3px;margin:16px 0}.track{grid-row:2;grid-column:1/3;height:23px}.b{font-size:17px}section{padding:14px}table{font-size:13px}}
</style>
<header><span>SAME SITES</span><span>STEM · 1.18</span></header>
<h1>What counts as the answer?</h1>
<p>Keep the detector, images and predicted errors fixed. Compare each displacement with four fitted references. The bars show the fraction inside the predicted radius. The dashed line marks 90%.</p>
<div class="controls"><label>Frame <select id="frame"><option value="-1">All five</option></select></label>
<label>Radius <b id="factor"></b> <input type="range" min="40" max="220" step="5" value="100" id="width" aria-label="Multiply predicted radius"></label><button id="reset">Reset</button></div>
<section><div id="chart" aria-live="polite"></div><small id="count"></small></section>
<p id="status"></p><h2>Check one measurement</h2>
<p><label>Shared cell <select id="unit"></select></label> &nbsp; <label>Frame <select id="time"></select></label></p>
<section><strong id="bound"></strong><table><thead><tr><th>Reference</th><th>Discrepancy</th><th>Inside radius?</th></tr></thead><tbody id="body"></tbody></table></section>
<p>A fit to the same image can share the detector’s noise. Averages A and B use separate sets of ten frames each. The final row uses the next single test frame, wrapping round to the first.</p>
<footer>One SrTiO₃ acquisition. The reference averages failed the 5 pm precision check. A wider radius can raise coverage without making measurements more accurate. No automatic acceptance.<br>Derived from <a href="https://zenodo.org/records/8190744">Vasudevan &amp; Duscher</a>, CC BY 4.0. All calculations run locally.</footer>
<script>
const rows=PAYLOAD,$=x=>document.getElementById(x),labels=['Same frame','Average A','Average B','Other frame'];
for(const f of [0,5,10,15,20])for(const x of ['time','frame'])$(x).add(new Option(String(f),f));
for(const id of new Set(rows.map(r=>r[1])))$('unit').add(new Option(String(id),id));
function draw(){
 const t=+$('frame').value,scale=+$('width').value/100,z=rows.filter(r=>t<0||r[0]===t);
 $('factor').textContent=scale.toFixed(2)+'×';
 $('chart').innerHTML=labels.map((v,i)=>{let n=z.filter(r=>r[3+i]<=r[2]*scale).length,p=n/z.length*100;return '<div class="row"><span>'+v+'</span><div class="track"><div class="bar" style="width:'+p+'%"></div></div><div class="b">'+p.toFixed(1)+'%</div></div>'}).join('');
 $('count').textContent=z.length.toLocaleString('en')+' matched queries · 493 cells · mean radius '+(scale*z.reduce((s,r)=>s+r[2],0)/z.length).toFixed(2)+' pm';
 $('status').textContent=scale===1?'Original estimates. The same-frame fit gives overcoverage. The separate frames give undercoverage.':'Exploratory change to the radius. The original prediction and test data are unchanged.';
 const p=rows.find(r=>r[0]===+$('time').value&&r[1]===+$('unit').value);
 $('bound').textContent='Upper radius '+(p[2]*scale).toFixed(2)+' pm';
 $('body').innerHTML=labels.map((l,i)=>'<tr><td>'+l+'</td><td>'+p[i+3].toFixed(2)+' pm</td><td>'+(p[i+3]<=p[2]*scale?'Yes':'No')+'</td></tr>').join('')
}
for(const k of ['time','unit','width','frame'])$(k).oninput=()=>{if(k==='frame'&&+$('frame').value>=0)$('time').value=$('frame').value;draw()};
$('reset').onclick=()=>{$('frame').value='-1';$('width').value='100';$('time').value='0';$('unit').selectedIndex=0;draw()};draw();
</script></html>"""
(w/'Compare.html').write_bytes(page.replace('PAYLOAD',json.dumps(values,separators=(',',':'))).encode())
