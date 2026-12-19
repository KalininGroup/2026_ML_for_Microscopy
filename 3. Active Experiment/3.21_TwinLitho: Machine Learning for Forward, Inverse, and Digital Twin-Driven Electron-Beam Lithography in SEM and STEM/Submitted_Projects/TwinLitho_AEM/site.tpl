<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TwinLitho · AEM, TU Darmstadt</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f3;color:#132e35;font:15px/1.5 system-ui,sans-serif}main,nav{max-width:1220px;margin:auto;padding:0 4%}header{background:#102e36;color:white}nav,.flex{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}nav{min-height:66px;padding-block:12px}a{color:inherit;text-underline-offset:4px}nav a{font-size:14px;margin-left:18px}strong{font-size:18px}em{color:#65dfbd;font-style:normal}h1{font-size:clamp(28px,4vw,47px);letter-spacing:-.04em;margin:4px 0 0;line-height:1.15}p{margin:10px 0;color:#455f66}h2{font-size:21px;margin:0}small,.tag{font: bold 12px monospace;letter-spacing:1px;color:#08735e}.intro{margin:30px 0 24px}button,select{cursor:pointer;border:1px solid #bdceca;border-radius:7px;background:white;color:#16393c;padding:9px 13px;font:600 14px system-ui}button:hover,select:hover{border-color:#008568}button[aria-pressed=true],#save{background:#006b5b;color:white;border-color:#006b5b}.panel{background:white;border:1px solid #d5e0dc;border-radius:14px;padding:20px;margin:16px 0}.controls,.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}.controls{margin-top:20px}label{font-size:14px;font-weight:600}output{float:right;color:#006b5b;font-family:monospace}input{width:100%;margin:12px 0 0;accent-color:#007860}.row{display:grid;grid-template-columns:155px 1fr;gap:15px;align-items:center}.grid{gap:10px}canvas{width:100%;display:block;aspect-ratio:1;image-rendering:pixelated;border-radius:5px}.lab{background:#102e36;color:white;padding:22px;border-radius:14px}.lab .row+.row{margin-top:14px}.labels{text-align:center;font-size:13px;color:#c4dbdd;margin-bottom:8px}.score{font-size:30px;font-weight:600;color:#74e6c6;letter-spacing:-1px}.measure{font:13px/1.75 monospace;color:#d1e4e6}.legend{margin-top:17px;font-size:13px;color:#cedddd}.ramp{display:inline-block;width:80px;height:9px;background:linear-gradient(90deg,#101d32,#116b85,#3ed5bd,#fff19a)}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:10px;text-align:right;border-bottom:1px solid #dbe5e1}td:first-child,th:first-child{text-align:left}tr:last-child{color:#006b5b;font-weight:bold}footer{margin:25px 0 40px}#msg{color:#ffe49e}summary{cursor:pointer;font-weight:bold}@media(max-width:750px){.controls,.grid{grid-template-columns:1fr 1fr}.row{display:block}.labels{display:none}.row>div:first-child{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:8px}.score{font-size:22px}.lab,.panel{padding:13px}.measure{font-size:12px}.grid>div:before{content:attr(data-name);font-size:12px}td,th{font-size:12px;padding:6px 3px}nav a{margin:0 12px 0 0}}
</style>
<header><nav><strong><em>AEM</em> &nbsp; / &nbsp; TU Darmstadt</strong><div><a href="#results">Results</a><a href="Report.pdf">Report</a><a href="https://github.com/AEM2026-Molina-Luna/TwinLitho-AEM">GitHub ↗</a></div></nav></header>
<main><div class="intro"><small>TWINLITHO-AEM &nbsp; / &nbsp; MICROSCOPY HACKATHON 3</small><h1>Inverse lithography lab</h1><p>Compare two dose plans for the same nanostructure. Change the process and see which features survive.</p></div>
<section class="panel"><div class="flex"><label>Target &nbsp;<select id="case"></select></label><div><button id="nom">Nominal</button> <button id="shift">Process shift</button></div><button id="save">Export maps ↓</button></div><div class="controls" id="controls"></div></section>
<section class="lab"><div class="row labels"><div>40 nm field</div><div class="grid"><span>Target</span><span>Planned dose</span><span>Developed</span><span>Error map</span></div></div><div id="rows"></div><div class="flex legend"><span>Dose &nbsp; 0 <i class="ramp"></i> 4</span><span><b style="color:#ff8268">■</b> Missed &nbsp; <b style="color:#54d8fa">■</b> Excess &nbsp; <b style="color:#8199ad">■</b> Overlap</span><span>0.5 nm / pixel</span></div><div id="msg" role="status"></div></section>
<p id="note"></p>
<details class="panel"><summary>How the simulator works</summary><p>The 20 target layouts and nominal plans are precomputed. Your browser recalculates the two-Gaussian exposure, gain, integer drift and threshold development locally. The halo width is 13 nm and its weight is 0.18. A pixel develops at exposure ≥ 1. IoU is overlap divided by union. Changing the process does not retrain the model or alter the dose plans.</p><p>Use the notebook for new seeds and live CPU inference. The v2 virtual microscope uses different optics and is evaluated separately. All results are synthetic.</p></details>
<section class="panel" id="results"><h2>Official benchmark · mean IoU</h2><p>Fixed results across the original splits. The controls above change the example only.</p><table><tr><th>Method</th><th>Held-out</th><th>Bowties</th><th>Shift</th></tr><tr><td>Physics · 35 steps</td><td>0.320</td><td>0.795</td><td>0.082</td></tr><tr><td>Supplied ML</td><td>0.207</td><td>0.794</td><td>0.097</td></tr><tr><td>Selected U-Net</td><td>0.850</td><td>0.945</td><td>0.261</td></tr></table><p>The Selected U-Net used 83% more mean dose than Physics 35 on held-out layouts and 2.29× its dose on bowties. The public process shift lies inside the training ranges.</p></section>
<footer><div class="flex"><b>Leopoldo Molina-Luna &amp; Daniel Vásquez</b><a href="benchmark.csv" download>Benchmark CSV</a><a href="TwinLitho_AEM.ipynb" download>Jupyter notebook</a><a href="TwinLitho_AEM_TU_Darmstadt.zip" download>Submission ZIP</a></div><p>Challenge 3.21 · Based on <a href="https://github.com/KenanElibol/TwinLitho">TwinLitho by Kenan Elibol</a> · Simulation only</p></footer></main>
<script>
const data=DATA_HERE;
function unpack(s){return new Float64Array(Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer)}
function blur(a,s){
 let r=Math.ceil(4*s),w=Array.from({length:2*r+1},(_,i)=>Math.exp(-.5*((i-r)/s)**2)),sum=w.reduce((x,y)=>x+y)
 w=w.map(x=>x/sum)
 for(let step of [80,1]){
 let b=new Float64Array(6400)
 for(let i=0;i<6400;i++){let p=step===1?i%80:Math.floor(i/80)
 for(let j=Math.max(-p,-r);j<=Math.min(79-p,r);j++)b[i]+=w[r+j]*a[i+j*step]}
 a=b}
 return a
}
function simulate(t,d,[core,gain,dx,dy]){
 let c=blur(d,core*2),h=blur(d,26),m=[],e=[],err=[],hits=0,union=0,total=0
 for(let i=0;i<6400;i++){
 let x=i%80-dx,y=Math.floor(i/80)-dy,j=y*80+x
 e[i]=x>=0&&x<80&&y>=0&&y<80?gain*(.82*c[j]+.18*h[j]):0
 m[i]=+(e[i]>=1);err[i]=t[i]+2*m[i];hits+=m[i]*t[i];union+=m[i]||t[i];total+=m[i]}
 return {dose:Array.from(d),exposure:e,developed:m,error:err,iou:hits/union,dice:2*hits/(union+hits),meanDose:d.reduce((a,b)=>a+b)/6400,empty:!total}
}
const el=id=>document.getElementById(id),keys=['core_nm','gain','dx_px','dy_px'],presets={nom:[1.1,1,2,-1],shift:[1.35,.87,4,0]}
for(let k of Object.keys(data))el('case').add(new Option(k.replace('_',' · '),k))
el('case').value='rings_102'
let inputs=['Core σ (nm)','Exposure gain','Drift X (px)','Drift Y (px)'].map((name,i)=>{
 let l=document.createElement('label'),s=document.createElement('input')
 l.append(name,document.createElement('output'),s);el('controls').append(l)
 let [min,max,step]=[[.6,2,.01],[.6,1.4,.01],[-6,6,1],[-6,6,1]][i]
 Object.assign(s,{type:'range',min,max,step,oninput:render});s.setAttribute('aria-label',name);return s})
const names=['Selected U-Net','Physics · 35 steps']
names.forEach((name,i)=>{
 let r=document.createElement('div');r.className='row'
 r.innerHTML='<div><b>'+name+'</b><div class="score" id="score'+i+'"></div><div class="measure" id="met'+i+'"></div></div><div class="grid">'+['Target','Dose','Developed','Error'].map((n,j)=>'<div data-name="'+n+'"><canvas aria-label="'+name+' '+n+'" width="80" height="80" id="map'+i+j+'"></canvas></div>').join('')+'</div>';el('rows').append(r)})
function paint(id,a,j){
 let ctx=el(id).getContext('2d'),img=ctx.createImageData(80,80)
 let stops=[[16,29,50],[17,107,133],[62,213,189],[255,241,154]]
 a.forEach((v,k)=>{
 let c=v?[224,249,242]:stops[0]
 if(j===3)c=[stops[0],[255,130,104],[84,216,250],[129,153,173]][v]
 if(j===1){let u=v*.75,i=Math.min(2,Math.floor(u));c=stops[i].map((x,z)=>x+(u-i)*(stops[i+1][z]-x))}
 img.data.set([...c,255],4*k)})
 ctx.putImageData(img,0,0)}
let exported
function render(){
 let id=el('case').value,[bits,...doses]=data[id],t=Array.from(bits,Number),p=inputs.map(s=>{s.previousElementSibling.value=s.value;return +s.value})
 for(let k in presets)el(k).setAttribute('aria-pressed',String(p.every((v,i)=>v===presets[k][i])))
 exported={schema:'TwinLitho-AEM.simulated-maps',version:1,pitch_nm:0.5,units:{core_nm:'nm',gain:'dimensionless',dx_px:'pixels',dy_px:'pixels',dose:'normalized dose',meanDose:'normalized dose',exposure:'threshold multiples',target:'binary',developed:'binary',error:'errorKey index',iou:'fraction',dice:'fraction'},layout:id,process:Object.fromEntries(keys.map((k,i)=>[k,p[i]])),shape:[80,80],order:'row-major',errorKey:['background','missed','excess','overlap'],target:t}
 let warnings=[]
 doses.forEach((s,i)=>{
 let r=simulate(t,unpack(s),p);exported[names[i]]=r
 el('score'+i).textContent=r.iou.toFixed(3)+' IoU'
 el('met'+i).textContent='Dose '+r.meanDose.toFixed(3)+' · Dice '+r.dice.toFixed(3)
 ;[t,r.dose,r.developed,r.error].forEach((a,j)=>paint('map'+i+j,a,j))
 if(r.empty)warnings.push(names[i]+' produced a blank pattern.')})
 el('msg').textContent=warnings.join(' ')
 el('note').textContent='Mean dose is in threshold units. '+(id.startsWith('bowtie')?'Shifted bowties are exploratory. The official bowtie score uses nominal conditions.':'Try process shift on dots 100 to see a failure case.')}
function preset(k){inputs.forEach((s,i)=>s.value=presets[k][i]);render()}
el('nom').onclick=()=>preset('nom');el('shift').onclick=()=>preset('shift')
el('case').onchange=render
el('save').onclick=()=>{let a=document.createElement('a');a.download=exported.layout+'.json';a.href=URL.createObjectURL(new Blob([JSON.stringify(exported)],{type:'application/json'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)}
preset('nom')
</script></html>
