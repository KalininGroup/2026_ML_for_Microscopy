"""Rebuild the standalone explorer and its static figure with Python 3.12+."""
import csv, json
from pathlib import Path
w=Path(__file__).resolve().parent
def read(n):
    with (w/"results"/(n+".csv")).open(encoding="utf-8") as f:return list(csv.DictReader(f))
ink="#122c42"; teal="#007568"; red="#af422e"; muted="#49677c"; line="#d6e0e5"
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="494" viewBox="0 0 1240 494"><rect width="1240" height="494" fill="#fafcfc"/><g font-family="Segoe UI,Arial,sans-serif">']
def txt(x,y,text,size=18,color=ink,bold=400,align="start"):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" font-weight="{bold}">{text}</text>')
def rect(x,y,l,h,c):svg.append(f'<rect x="{x}" y="{y}" width="{l}" height="{h}" rx="2" fill="{c}"/>')
def dot(x,y,c):svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{c}"/>')
def finish(k,title,intro,controls,body,js,data):
    art="".join(svg)+"</g></svg>"
    (w/(k+".svg")).write_text(art,encoding="utf8")
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>"""+title+"""</title><style>
    *{box-sizing:border-box}body{background:#edf3f4;color:#122c42;font:18px/1.5 'Segoe UI',sans-serif;max-width:1120px;padding:4vw 20px;margin:auto}h1{font-size:clamp(28px,5vw,47px);letter-spacing:-.04em;line-height:1.13;margin:10px 0}main,section{background:white;border-radius:10px;padding:2vw 3vw;margin:22px 0}p{max-width:78ch}strong,h3{color:#00665d}h3{font-size:16px;letter-spacing:1px}label{display:inline-block;margin:5px 16px 5px 0;font-weight:600}select{font:inherit;font-weight:500;display:block;padding:7px;border-radius:4px;border:1px solid #718695;background:white;color:#122c42}td,th{text-align:right;font-variant-numeric:tabular-nums;padding:7px 10px;border-bottom:1px solid #d5e0e6}td:first-child,th:first-child{text-align:left}table{width:100%;border-collapse:collapse;white-space:nowrap}article{overflow:auto}summary{cursor:pointer;font-weight:600;color:#00665d}svg{width:100%;height:auto;min-width:740px}a{color:#00665d}#answer{font-size:22px;letter-spacing:-.015em}details{margin-top:22px}small{color:#415e73}.bad{color:#a03928}
    </style><h3>ML FOR MICROSCOPY &nbsp; / &nbsp; 2026 &nbsp; / &nbsp; FAU ERLANGEN</h3><h1>"""+title+"</h1><p>"+intro+"</p><main>"+controls+'<div aria-live="polite" id="answer"></div><article id="table"></article>'+body+"""</main><section><summary style="cursor:auto">Fixed reference figure · original settings</summary><article>"""+art+"""</article></section><small>Rohitdutt Pujari · Data embedded in this page. No connection required.</small><script>
    const data="""+json.dumps(data,separators=(',',':'))+""";
    function pick(name){return document.getElementById(name).value}
    function draw(headers,rows){document.querySelector('#table').innerHTML='<table><thead><tr>'+headers.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map((v,i)=>i?'<td>'+v+'</td>':'<th scope="row">'+v+'</th>').join('')+'</tr>').join('')+'</tbody></table>'}
    const signed=x=>'<b class="'+(x<0?'bad':'')+'">'+(x>0?'+':'')+x.toFixed(2)+'</b>';
    const ans=document.querySelector('#answer');document.querySelectorAll('select').forEach(e=>e.onchange=render);
    """+js+"\nrender();</script></html>"
    (w/'Compare.html').write_text(page,encoding='utf8')
def menu(k,label,choices):
    return '<label>'+label+'<select id="'+k+'">'+''.join('<option value="'+str(x)+'">'+str(y)+'</option>' for x,y in choices)+'</select></label>'

t=read("totals");d=[r for r in read("dates") if r["hy"]=="hybrid" and r["base"]=="search" and r["stratum"]=="all"]
caps=[10,15,20,25,30,40,50]
txt(38,45,"How often did the controller stop at the expert setting?",30,ink,700)
txt(38,79,"40 volumes · 25,346 starts per budget · equal volume weights · held-out acquisition dates",19,muted)
txt(40,127,"Exact stops (%)",20,ink,650)
for j,(arm,label,c) in enumerate([("search","Search",ink),("hybrid","With corrections",teal)]):
    dot(312+j*113,120,c);txt(326+j*113,127,label,18,c,600)
for y in [0,20,40,60,80]:
    rect(86,412-3*y,512,1,line);txt(73,418-3*y,str(y),16,muted,400,"end")
for j,arm in enumerate(["search","hybrid"]):
    pts=[];color=[ink,teal][j]
    for cap in caps:
        r=next(r for r in t if r["arm"]==arm and int(r["cap"])==cap)
        x=91+12.5*(cap-10);y=412-3*float(r["exact"]);pts.append(f"{x},{y}")
        if not j:txt(x,438,cap,17,muted,400,"middle")
        dot(x,y,color)
    svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="3"/>')
txt(340,471,"Image budget",17,muted,600,"middle");rect(650,105,1,345,line)
txt(686,127,"Change at 25 images (percentage points)",20,ink,650)
rect(923,155,1,278,ink)
for j,r in enumerate(a for a in d if int(a["cap"])==25):
    v=float(r["diff"]);c=red if v<0 else teal;y=175+j*39
    txt(686,y+6,r["date"][5:],18,ink,600)
    rect(923+min(0,v*7),y-9,abs(v*7),18,c)
    txt(1190,y+6,f"{v:+.2f}",18,c,650,"end")
txt(686,469,"4 of 7 dates improved. The plan required 6.",18,ink,600)
finish("budget","Travel Limits · Compare controllers","Change the image budget to see how much learned corrections add to the same search. Each volume carries the same weight. Counts pool all starts across volumes.",
 menu("cap","Images",[(x,x) for x in [25,10,15,20,30,40,50]])+menu("part","Breakdown",[("date","Dates"),("score","Image searches"),("controls","Controls and upstream")]),
 """<p>Dates use month and day. A positive change favours learned corrections. Exits and timeouts fail. Query-only runs charge a different cost. The flag-only arm reads the simulator boundary status and ignores the image.</p><details><summary>What would have qualified?</summary><p>At 25 images, gain at least five points, improve six dates, keep a positive gain after deleting any one date, and beat both shuffled controls by five points. The first three requirements failed. Other budgets are secondary. No specimen-level split was available.</p></details>""",
 """function render(){
 let c=pick("cap"),r=data.t.filter(a=>a.cap===c),get=n=>r.find(a=>a.arm===n),s=+get('search').exact,h=+get('hybrid').exact,days=data.d.filter(a=>a.cap===c);
 ans.innerHTML='<p><strong>'+h.toFixed(2)+'% with corrections</strong> versus '+s.toFixed(2)+'% with search alone. Change of '+signed(h-s)+' points. '+days.filter(a=>+a.diff>0).length+' of 7 dates improved.</p>';
 if(pick('part')==='date')draw(['Date','Volumes','Change (pp)','Without date (pp)'],days.map(a=>[a.date,a.n_vol,signed(+a.diff),signed(+a.without_date)]));
 else{
 const names=pick('part')==='score'?{search:'Selected search',hybrid:'Selected + learned',raw:'Full resolution',rawH:'Full + learned',half:'Half resolution',halfH:'Half + learned',blur:'Blur only',blurH:'Blur + learned',multi:'Four scales',multiH:'Four scales + learned'}:{stay:'Stop immediately',two:'Learned only',probe:'Probes only + search',swap:'Shuffled + search',random:'Random + search',metadata:'Flag only',hill_cam:'Hill climb',sweep_cam:'Coordinate sweep',hill_up:'Hill climb · query only',sweep_up:'Sweep · query only'};
 draw(['Method','Exact','Hits','Wrong','Exits','Timeouts'],Object.keys(names).map(k=>{let a=get(k);return [names[k],(+a.exact).toFixed(3)+'%',a.hits,a.wrong,a.exits,a.timeout]}));}}""",dict(t=t,d=d))
