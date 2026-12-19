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

r=read("summary")
txt(38,46,"The projected column responds differently when only titanium moves",30,ink,700)
txt(38,82,"Signed response to ±10 pm · ideal optics · 15.625 pm per pixel · 500 peak counts · 128 paired cells per row",19,muted)
for i,(c,t) in enumerate([(ink,"Raw"),(teal,"Smoothed")]):
    dot(939+i*99,125,c);txt(951+i*99,131,t,17,c,650)
for j,pos in enumerate(["Ti","column"]):
    x=42+602*j
    txt(x,145,["Ti moves, oxygen stays fixed","Ti and oxygen move together"][j],22,ink,650)
    for k,m in enumerate(["unet","starter","fit"]):
        z=next(a for a in r if (a["scene"],a["axis"],a["pixel"],a["peak"],a["pm"],a["method"])==(pos,"both","15.625","500","10",m))
        y=200+73*k
        txt(x,y+5,["U-Net","Starter","Gaussian fit"][k],18,ink,600)
        for i,col in enumerate(["raw","smooth"]):
            gain=float(z[col]);c=[ink,teal][i]
            rect(x+122,y-20+i*24,gain*342,16,c);txt(x+133+gain*342,y-6+i*24,f"{gain:.3f}",16,c,650)
    rect(x+122,166,1,215,line)
    txt(x+122,405,"0",16,muted);txt(x+463,405,"1.0",16,muted,400,"middle")
txt(38,465,"Gain = measured change / imposed change. This simulation tests the image and detector together.",19,ink,600)
menu0=menu("scene","Intervention",[("Ti","Ti only"),("column","Ti + O"),("minus6","Ti · −6 mrad"),("plus6","Ti · +6 mrad"),("astig","Ti · astigmatism"),("analytic","Analytic control")])
menu0+=menu("pm","Shift, pm",[(10,"±10"),(5,"±5"),(20,"±20")])+menu("pixel","pm / pixel",[("15.625","15.625"),(max((t["pixel"] for t in r),key=float),"21.764")])
menu0+=menu("peak","Peak counts",[(500,500),(50,50),(0,"No noise")])+menu("axis","Axis",[("both","Both"),("x","x"),("y","y")])
finish("response","Same Sites · Which atoms moved?","A detector sees a projected column. In this simulated crystal, the titanium and oxygen atoms can move separately. Compare the signed response before and after smoothing.",menu0,
"""<p>Each row uses the same cells at both signs and both filter settings. A gain of 0.5 means a 10 pm measured difference for a 20 pm imposed difference. “Cross” is absolute perpendicular response before smoothing. Empty values mean no eligible measurement.</p><details><summary>How to read the controls</summary><p>For Ti alone, compare against the raw, noiseless fit to the same image model. A unit response is a useful control when the whole column moves. The fit is an image reference. It cannot certify experimental accuracy. We average within each phase and axis and then take the median. Repeated cells share one simulated lattice.</p></details>""",
"""function render(){
let rows=data.filter(a=>['scene','pm','pixel','peak','axis'].every(k=>a[k]===pick(k))),fmt=x=>x===''?'—':(+x).toFixed(3);
let u=rows.find(a=>a.method==='unet');
ans.innerHTML='<p><strong>U-Net gain '+fmt(u.raw)+' before smoothing, '+fmt(u.smooth)+' after.</strong> '+u.paired+' of '+u.n+' available.'+(u.poor_support==='True'?' Low availability.':'')+'</p>';
draw(['Detector','Paired','Raw','Smoothed','Cross','Noiseless fit','Joint pass, raw → smooth'],rows.map(a=>[({unet:'U-Net',fit:'Gaussian fit',starter:'Starter'})[a.method],a.paired+'/'+a.n,fmt(a.raw),fmt(a.smooth),fmt(a.raw_abs_cross),fmt(a.fit_ref),a.pass_raw===''?'n/a':a.pass_raw+' → '+a.pass_smooth]));
}""",r)
