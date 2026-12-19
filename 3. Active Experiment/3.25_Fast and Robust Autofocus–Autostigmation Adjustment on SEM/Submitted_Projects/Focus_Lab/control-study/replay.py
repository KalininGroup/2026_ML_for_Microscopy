"""Build the offline scoreboard and matched motion replay from the original trajectory logs."""
import json,csv
from pathlib import Path
w=Path(__file__).parent
root=w/'controller-results'
sets={}
for f in sorted(root.glob('*.jsonl')):
    for line in f.read_bytes().splitlines():
        r=json.loads(line)
        s=('day' if r['split'].startswith('day') else 'fold')+'-'+r['condition']
        pos=r['start_offset']
        trace=[]
        for _,obs in r['path']:
            pos=[i+j for i,j in zip(pos,obs)]
            trace.append(pos)
        assert pos==r['final_offset']
        # Each displacement component fits a single letter. The HTML decodes the coordinates.
        enc=''.join(chr(78+i)for point in trace for i in point)
        assert all('A'<=c<='Z' for c in enc)
        k=r['volume_id']+' '+','.join(map(str,r['start_offset']))
        bucket=sets.setdefault(s,{}).setdefault(k,{})
        bucket[r['method']]=[r['outcome'],enc]
for name,rows in sets.items():
    assert len(rows)==1280
    for k,row in rows.items():
        if name.startswith('day'): row['gradient']=sets[name.replace('day','fold')][k]['gradient']
        assert len(row)==5
vols={r['volume_id']:r['acquired_date'] for r in csv.DictReader((w/'volumes.csv').open(encoding='utf-8-sig'))}
template="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Travel Limits · Compare controllers</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1020px;padding:3vw 20px 34px;background:#f5f7f6;color:#102f40;font:16px/1.48 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}h1{font:500 clamp(31px,5.3vw,56px)/1.07 Cambria,serif;margin:12px 0}h2{font-size:21px;margin:0 0 8px}p{margin:8px 0}.eyebrow{letter-spacing:1.6px;color:#0b6868;font-weight:700;font-size:13px;border-top:4px solid;padding-top:14px}section{margin-top:19px;border:1px solid #c5d6d7;background:white;padding:clamp(12px,2.4vw,25px);border-radius:11px}.row{display:flex;align-items:end;gap:12px;flex-wrap:wrap}label{display:flex;flex-direction:column;gap:4px;min-width:0;font-size:14px;font-weight:600;flex:1 1 152px}select,button{padding:9px 10px;font:inherit;color:#123445;background:white;border:1px solid #849ca4;border-radius:6px;max-width:100%}button{background:#124955;color:white;font-size:14px;cursor:pointer}select:focus-visible,button:focus-visible,input:focus-visible{outline:3px solid #e08b34;outline-offset:3px}#msg{font-size:18px;font-weight:600;margin:19px 0 8px}.scores{width:100%;border-collapse:collapse;text-align:right;font-size:15px}.scores th,.scores td{padding:7px 4px;border-bottom:1px solid #e0e6ea}.scores th:first-child,.scores td:first-child{text-align:left}.scores tr:first-child td{font-weight:bold;background:#e1f4ef}.small,footer{font-size:14px;color:#455f6b;margin-top:12px}.bar{height:9px;background:#e0e6ea;min-width:75px;border-radius:3px}.bar i{display:block;height:100%;background:#167d75;border-radius:3px}#path{width:100%;height:auto}input{width:100%;accent-color:#147d76}#states{display:grid;grid-template-columns:1fr 1fr;gap:10px}#states div{background:#edf5f4;padding:11px;border-left:4px solid #006c66}#states div+div{background:#eff1fa;border-left-color:#5444a2}#states b{display:block}footer{margin-top:20px}a{color:#006762}@media(max-width:640px){.scores{font-size:12px}.scores th,.scores td{padding:6px 2px}.scores th:nth-child(2),.scores td:nth-child(2){display:none}body{padding:14px 10px}.row{gap:7px}.row label{flex:1 1 135px}#states{grid-template-columns:1fr}.small{font-size:13px}}
</style>
<div class="eyebrow">TRAVEL LIMITS &nbsp; / &nbsp; 3.25 &nbsp; · &nbsp; SEM-FASTGYM</div>
<h1>Where did the controller stop?</h1>
<p>Choose a test split and travel rule. Compare the same starts under each policy. An exact stop matches focus and both stigmator settings.</p>
<section><div class="row"><label>Hold out<select id="split"><option value="fold">Volumes</option><option value="day">Dates</option></select></label><label>Travel rule<select id="rule"><option value="open">Margin of 2</option><option value="clamp">Hard clamp</option></select></label><label>Test group<select id="subset"></select></label><button id="failure">See August 27</button><button id="reset">Reset</button></div>
<p id="msg" role="status"></p><table class="scores"><thead><tr><th>Controller</th><th aria-label="Fraction correct"></th><th>Exact</th><th>Wrong</th><th>Exits</th><th>Images¹</th></tr></thead><tbody id="stats"></tbody></table>
<p class="small">¹ Mean images per start, including the first image and blocked moves. Limit of 50. Margin 2 permits synthetic images beyond the grid. A clamp limits movement to the recorded grid. Ong and MAPFoSt use adapted settings.</p></section>
<section><h2>Replay two controllers</h2><p>Trace how far each controller was from the target after every image. The controller never saw these absolute offsets.</p>
<div class="row"><label>Compare the hybrid with<select id="method"></select></label><label>Start · volume and (Z, X, Y)<select id="start"></select></label><button id="miss">Next hybrid miss</button></div>
<svg id="path" viewBox="0 0 820 218" role="img" aria-label="Distance in grid steps after each acquired image"></svg>
<label><span id="t"></span><input type="range" min="1" max="50" value="1" id="step"></label>
<div id="states"></div><p class="small">Distance adds the absolute offsets on all three axes. Passing through zero is insufficient. The controller must issue STOP there. A line ends at the last image or exit. The text holds the last state.</p></section>
<footer>Simulation on 40 volumes from Zhang et al. · <a href="https://doi.org/10.5281/zenodo.25042491">SEM-FASTGym V1.0</a> · CC BY 4.0 · The archive does not identify independent specimens. The seven dates reuse the starts from the five volume folds. Local search needs no training, so its paths are reused. <a href="controller-results/fields.csv">Field table</a></footer>
<script>
const data=DATASET, dates=DATEMAP, $=k=>document.getElementById(k);
const names={hybrid:'Hybrid',gradient:'Local search',learned:'Trees alone',map:'MAPFoSt',ong:'Ong'},keys=Object.keys(names);
const vol=k=>k.split(' ')[0], day=k=>dates[vol(k)], xyz=k=>k.split(' ')[1].split(',').map(Number);
let z,choices;
for(let k of keys.slice(1))$('method').add(new Option(names[k],k));
$('subset').add(new Option('All 40 volumes','all'));
for(let s of [...new Set(Object.values(dates))].sort())$('subset').add(new Option(s,s));
for(let v of Object.keys(dates).sort())$('subset').add(new Option(v,v));
function scores(){
 let sub=$('subset').value;
 z=data[$('split').value+'-'+$('rule').value];
 choices=Object.keys(z).filter(k=>sub==='all'||sub===vol(k)||sub===day(k)).sort();
 let n=choices.length;
 let rows=keys.map(m=>{let a=choices.map(k=>z[k][m]),c=a.filter(v=>v[0]==='success').length,e=a.filter(v=>v[0]==='left_area').length;
 return [c,n-c-e,e,(a.reduce((s,v)=>s+1+v[1].length/3,0)/n).toFixed(1)]});
 $('msg').textContent=rows.every(r=>!r[0])?'All five methods missed every one of these '+n+' starts.':'Hybrid · '+rows[0][0]+' of '+n+' correct ('+(100*rows[0][0]/n).toFixed(1)+'%)';
 $('stats').innerHTML=rows.map((r,i)=>'<tr><td>'+names[keys[i]]+'</td><td><div class="bar"><i style="width:'+100*r[0]/n+'%"></i></div></td>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
 let old=$('start').value;$('start').replaceChildren();for(const k of choices)$('start').add(new Option(vol(k)+' · ('+xyz(k).join(', ')+')',k));
 if(choices.includes(old))$('start').value=old;
 play();
}
function decode(m,k){
 const [end,code]=z[k][m],ps=[xyz(k)];
 for(let i=0;i<code.length;i+=3)ps.push([...code.slice(i,i+3)].map(c=>c.charCodeAt(0)-78));
 return {ps,end,m,ds:ps.map(p=>p.reduce((s,x)=>s+Math.abs(x),0))};
}
function play(){
 const k=$('start').value, pair=['hybrid',$('method').value].map(m=>decode(m,k)), max=Math.max(4,...pair.flatMap(o=>o.ds)),n=+$('step').value;
 const x=i=>46+i*15.25,y=d=>178-145*d/max;
 let g='<g font-size="17" fill="#455f6b"><text x="46" y="19">Distance in grid steps</text>';
 for(let a of [max,Math.floor(max/2),0])g+='<text x="5" y="'+(y(a)+5)+'">'+a+'</text><path d="M46 '+y(a)+'h748" stroke="#ccdadd"/>';
 for(let a of [1,10,20,30,40,50])g+='<text text-anchor="middle" x="'+x(a-1)+'" y="205">'+a+'</text>';
 g+='</g><path d="M'+x(n-1)+' 28v156" stroke="#ac5e11" stroke-width="2"/>';
 let txt='';
 pair.forEach(({m,ps,end,ds},j)=>{
 const c=j?'#5444a2':'#006c66',i=Math.min(n,ps.length)-1;
 g+='<polyline stroke="'+c+'" stroke-width="3" '+(j?'stroke-dasharray="6 4"':'')+' fill="none" points="'+ds.map((d,l)=>x(l)+','+y(d)).join(' ')+'"/><circle cx="'+x(i)+'" cy="'+y(ds[i])+'" r="'+(j?4:6)+'" fill="'+c+'"/>';
 txt+='<div><b>'+names[m]+(j?' · dashed':' · solid')+'</b>Image '+(i+1)+' · ('+ps[i].join(', ')+')<br>'+(n<ps.length?'In progress':({success:'Exact stop',wrong_stop:'Wrong stop',left_area:'Area exit'})[end])+'</div>';
 });
 $('path').innerHTML=g;$('states').innerHTML=txt;$('t').textContent='Acquisition '+n+' / 50  ·  '+day(k);
}
for(let id of ['rule','split','subset'])$(id).onchange=scores;
for(let id of ['start','method','step'])$(id).oninput=play;
$('miss').onclick=()=>{let i=$('start').selectedIndex;for(let j=1;j<=choices.length;j++){let k=choices[(i+j)%choices.length];if(z[k].hybrid[0]!=='success'){$('start').value=k;$('step').value=z[k].hybrid[1].length/3+1;play();return}}};
$('failure').onclick=()=>{$('split').value='day';$('subset').value='2026-08-27';$('step').value=50;scores()};
$('reset').onclick=()=>{$('split').value='fold';$('rule').value='open';$('subset').value='all';$('method').value='gradient';$('step').value=1;$('start').value='';scores()};
scores();</script></html>"""
(w/'Replay.html').write_bytes(template.replace('DATASET',json.dumps(sets,separators=(',',':'),sort_keys=True)).replace('DATEMAP',json.dumps(vols)).encode())
