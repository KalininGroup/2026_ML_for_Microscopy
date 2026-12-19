"""Two-page brief derived from the embedded viewer data, rendered locally."""
from pathlib import Path
import json,csv,sys
from playwright.sync_api import sync_playwright
wd=Path(__file__).parent.resolve()
html=(wd/'Inspect.html').read_text(encoding="utf-8")
obj,_=json.JSONDecoder().raw_decode(html.split('const data=')[1])
assert obj['counts']['changed']=='2015' and len(obj['dates'])==7
a=obj['draws'][0]
def table(head,rows):
    return '<table><tr>'+''.join('<th>'+v+'</th>'for v in head)+'</tr>'+''.join('<tr>'+''.join('<td>'+x+'</td>'for x in r)+'</tr>' for r in rows)+'</table>'
def num(x,prec=3):return f'{float(x):.{prec}f}'.replace('-','−')
def change(x,d=2):return f'{float(x):+.{d}f}'.replace('-','−')
def rate(x):return num(float(x)*100,2)+'%'
def bars(x):
    v=float(x)
    return '<div class="bar"><span style="width:'+str(abs(v)/2.1*100)+'%"></span></div>'
def page(k,body):
    return f"""<article><header><span>TRAVEL LIMITS &nbsp; / &nbsp; 3.25 &nbsp; · &nbsp; RESEARCH SUPPLEMENT</span><span>16 DECEMBER 2026</span></header>
    <main>{body}</main>
    <footer><span>Rohitdutt Pujari &nbsp; · &nbsp; FAU Erlangen &nbsp; / &nbsp; SEM-FASTGym V1.0</span><span>PAIRED PROBE STUDY &nbsp; &nbsp; 0{k} / 02</span></footer></article>"""
title="""<!doctype html><meta charset="utf-8"><title>One focus probe · Paired SEM test</title>
<style>@page{size:210mm 297mm;margin:0}*{box-sizing:border-box}body{margin:0;color:#122f43;font:15px/1.39 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums;-webkit-print-color-adjust:exact}article{width:210mm;height:296.8mm;padding:34px 46px;break-after:page;position:relative}article:last-child{break-after:auto}header,footer,.row,.stats{display:flex;align-items:center;justify-content:space-between}header,footer,.meta{font-weight:600;letter-spacing:.55px;font-size:12px;color:#425f71}header{border-top:5px solid #00695d;padding:10px 0 0}main{padding-top:23px}footer{position:absolute;left:46px;right:46px;bottom:26px;border-top:1px solid #aebfc6;padding-top:10px;font-size:11px}h1,h2,p{margin:0}h1{font-size:38px;line-height:1.07;font-weight:700;letter-spacing:-1.3px;margin:6px 0 11px}h2{font-size:21px;letter-spacing:-.4px;margin:17px 0 6px}p{margin:6px 0 9px}a,b,.meta{color:#00695d}aside{background:#e8f4f2;margin:16px 0 12px;border-left:4px solid #007568;padding:12px 15px}.stats{background:#122f43;color:white;margin:15px 0;padding:16px 22px;border-radius:6px;gap:14px}.stats div{flex:1;font-size:13px;color:#bae6de}.stats b{font-size:30px;line-height:1.2;color:white;display:block;margin-bottom:3px}table{border-collapse:collapse;font-size:14px;width:100%;margin:10px 0}td,th{text-align:right;border-bottom:1px solid #ccd9df;padding:4px 7px;white-space:nowrap}th{background:#eef3f6}td:first-child,th:first-child{text-align:left}.bar{width:139px;position:relative;background:#edf2f2;height:13px}.bar span{height:13px;position:absolute;right:0;top:0;background:#017567}.row{align-items:flex-start;gap:14px;margin:15px 0 6px}.row img{width:183px;display:block}figure{margin:0}figcaption,.small{font-size:12.5px;color:#425e70;line-height:1.35;margin-top:5px}.row .data{flex:1}.data table{font-size:13px}.data td,.data th{padding:6px 5px}.data b{font-size:15px}p.key{font-size:17px}.meta{letter-spacing:1.5px}</style>"""
one="""<div class="meta">FIRST CORRECTION &nbsp; / &nbsp; 3,424 PAIRED STARTS</div>
<h1>A simulated probe changed<br>59% of first moves</h1>
<p class="key">At the same SEM setting, the controller landed closer to the expert position on average when one focus image was reconstructed. The size of the effect varied sharply across dates.</p>
<div class="stats"><div><b>3.967</b>steps left · recorded</div><div><b>3.465</b>steps left · simulated</div><div><b>−0.502</b>paired change in steps</div></div>
<h2>First-move error by acquisition date</h2>"""
one+=table(['Date','Starts','Recorded','Simulated','Change','Reduction in steps'],[[r['date'][5:],r['n'],num(r['A_error']),num(r['B_error']),change(r['delta'],3),bars(r['delta'])]for r in obj['dates']])
one+="""<p class="small">Dates show month and day. Error sums the absolute grid offsets in focus and both stigmator axes after the first command. We first average starts within each volume, then volumes per date, then the seven dates equally. Negative means closer. The scale is in lattice steps and has no physical distance calibration.</p>
<aside><b>The planned sensitivity check passed.</b> We required a mean change of at least 0.10 step in magnitude, the same direction on six dates and the same sign after dropping any date. The date means all decreased. Removing 8 October, the largest contributor, reduced the effect to −0.246 step.</aside>
<h2>Which moves improved and which got worse?</h2>
<p>Of 3,424 starts, 2,015 changed their first command. The first move landed closer in 1,263 cases and farther away in 546. The residual was unchanged in 1,615, including 206 with a different command. The mean absolute paired change was 0.894 step with dates equally weighted.</p>
<p>Error fell on average in 37 of 40 volumes. In four additional simulated noise draws, the change ranged from −0.514 to −0.504 step. One calibration optimizer stopped abnormally on volume 02. We kept that volume in the primary result. Excluding it gave −0.496 step.</p>
<p class="small">This is an exploratory evaluation on previously studied data. The local protocol, code and hashes were fixed before scoring the substitutions. The 0.10 threshold is a research criterion. Seven dates may share specimens.</p>"""
e=next(t for t in obj['examples']if t['volume']=='vol_04'and t['index']==4)
assert e['cmd']==[[1,-1,-3,5],[1,2,-3,2]]
two="""<div class="meta">CONTROLLED INPUT &nbsp; / &nbsp; 25-IMAGE BUDGET</div>
<h1>Can the search repair the first move?</h1>
<p>One step inside a focus face, a real outward image is available. We also reconstructed that image from the starting frame using the upstream beam model fitted without outer-shell pixels. The fit uses the centre spectrum. Only the first regressor input changes. The search keeps its original score table and pays the same image charges.</p>"""
two+='<div class="row">'+''.join('<figure><img src="'+e[k]+'"><figcaption>'+txt+'</figcaption></figure>' for k,txt in [('real','Recorded probe'),('sim','Reconstructed probe')])
two+='<div class="data"><b>Volume 04 · start 4 · unit steps</b>'+table(['','Real','Simulated'],[['Move','[1, −1, −3]','[1, 2, −3]'],['Error','5 steps','2 steps'],['Images','24','13'],['Stop','Exact','Exact']])+'</div></div>'
two+="""<p class="small">Starting offset [−2, −2, 2] in focus, X and Y. Both runs recovered. This illustration is the middle indexed start among 29 March cases where the first move improved. The viewer also shows ties and worse moves.</p>
<h2>Exact stops by image 25</h2>"""
two+=table(['Search after correction','Recorded','Simulated','Change (pp)','Gained','Lost'],[[name,rate(a[t+'_A_exact']),rate(a[t+'_B_exact']),change(a[t+'_net_pp']),obj['counts'][t+'_rescued'],obj['counts'][t+'_lost']] for t,name in [('unit','Unit steps'),('coarse','Two then one')]])
two+="""<p class="small">Rates give each date equal weight. Counts pool starts. A valid stop must match all three expert coordinates. Exits and timeouts fail. On 3 April, both schedules lost exact stops despite the better average first correction.</p>
<h2>What this result means</h2>
<p>Reconstructing a single input can make this controller appear more accurate. The reconstruction shares a source image with the starting view and uses a centre-referenced fit. This test cannot separate blur, noise and shared image structure. It cannot tell us the true result outside the recorded range or the performance on a new specimen.</p>
<aside><b>Next test.</b> Keep the physical target fixed. Shift the allowed observation window so the target lies off-centre. Compare image-only methods on real frames against a controller using geometry alone, with matched starts and move costs.</aside>
<p class="small">Data and example adapted from <a href="https://doi.org/10.5281/zenodo.25042491">Zhang et al., SEM-FASTGym V1.0</a> under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. <a href="https://github.com/zzy-kevin/SEM-FASTGym/blob/95d5048c8623050ba747a8a16940952c23c87350/sem_fastgym/oob_synth.py#L381-L395">Renderer</a>. The earlier pilot preceded the event. Codex implemented this study and analyzed the results. Claude Fable 5.2 reviewed the design. Private supplement, separate from the entry.</p>"""
with sync_playwright()as pw:
    path=next((Path.home()/'AppData/Local/ms-playwright/chromium_headless_shell-1248').rglob('chrome-headless-shell.exe'),None)
    b=pw.chromium.launch(executable_path=str(path) if path else None,headless=True)
    p=b.new_page()
    p.set_content(title+page(1,one)+page(2,two))
    p.evaluate('()=>document.fonts.ready')
    remaining=p.evaluate("Array.from(document.querySelectorAll('article')).map(a=>a.querySelector('footer').getBoundingClientRect().top-a.querySelector('main').getBoundingClientRect().bottom)")
    print('footer clearance',remaining)
    p.pdf(path=str(wd/'Probe report.pdf'),print_background=True,prefer_css_page_size=True)
    b.close()
    assert min(remaining)>10
import pypdfium2 as pd
doc=pd.PdfDocument(str(wd/'Probe report.pdf'))
assert len(doc)==2
for i,page in enumerate(doc):page.render(scale=.85).to_pil().save(wd/f'page{i+1}.png')

