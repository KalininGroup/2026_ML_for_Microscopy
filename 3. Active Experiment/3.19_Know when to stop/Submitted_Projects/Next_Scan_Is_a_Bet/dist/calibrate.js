import {cases,budget} from './assets/calibration-data.js';
const el=id=>document.getElementById(id);
const number=x=>x.toFixed(1);
const asset=(id,file,alt)=>{const img=el(id),src='assets/'+file;if(img.getAttribute('src')!==src)img.setAttribute('src',src);img.alt=alt;};
const viewName={bse_low:'Fast BSE',bse_high:'Slow BSE',se_low:'Fast SE',se_high:'Slow SE'};
const ruleName={bright:'bright-pixel threshold',dark:'dark-pixel threshold',filterdark:'median filter + dark-pixel threshold'};
let c=0,v=0;
cases.forEach((x,i)=>el('pick').add(new Option(x.label,i)));
function renderCase(){
 const item=cases[c],x=item.views[v];
 el('case-title').textContent=item.title;el('case-intro').textContent=item.intro;
 el('choices').replaceChildren(...item.views.map((p,i)=>{let b=document.createElement('button');b.type='button';b.textContent=p.title;b.setAttribute('aria-pressed',String(v===i));b.onclick=()=>{v=i;renderCase();el('choices').children[i].focus();};return b;}));
 asset('scan',x.scan,`Recorded scan ${x.source}: ${viewName[x.view]}`);
 asset('mask',x.overlay,'False positives marked amber; false negatives marked cyan.');
 el('mask').hidden=!el('overlay').checked;el('tile').toggleAttribute('hidden',!el('hotspot').checked);
 const box=el('tile').querySelector('rect');box.setAttribute('x',x.max_tile_x*128);box.setAttribute('y',x.max_tile_y*128);
 const bar=x.width>45?20:5;
 el('scale').textContent=bar+' µm';el('scale').style.setProperty('--bar',100*bar/x.width+'cqw');
 el('caption').textContent=`#${x.source} · ${viewName[x.view]} · ${x.dwell.toFixed(1)} µs/pixel · 10 kV · ${ruleName[x.method]}`;
 const cells=[['Area error',number(x.area_error_pp)+' pp'],['Mask overlap (IoU)',number(x.iou_pct)+'%'],['All misclassified pixels',number(x.total_wrong_pp)+'%'],['Worst tile area error',number(x.max_tile_error_pp)+' pp']];
 el('stats').replaceChildren(...cells.map(([k,n])=>{const div=document.createElement('div'),a=document.createElement('dt'),b=document.createElement('dd');a.textContent=k;b.textContent=n;div.append(a,b);return div;}));
 el('note').textContent=`${number(x.pred_pct)}% estimated vs. ${number(x.truth_pct)}% annotated. ${number(x.fp_pp)}% of the crop falsely marked + ${number(x.fn_pp)}% missed. Those errors subtract in the area estimate, but add in the mask.`;
}
el('pick').onchange=()=>{c=+el('pick').value;v=0;renderCase();};
el('overlay').onchange=()=>{el('mask').hidden=!el('overlay').checked;};
el('hotspot').onchange=()=>{el('tile').toggleAttribute('hidden',!el('hotspot').checked);};
renderCase();

const sc={
 adaptive:['Adaptive','#70d9ff',''],random_matched:['Same-spend random','#ffc678',''],no_rescan:['Filter and stop','#f4f5ea','7 4'],hindsight:['Hindsight','#b6a0ff','4 5'],
 switch_only:['Switch whenever affordable'],slow_only:['Longer BSE whenever affordable'],slow_se_only:['Longer SE whenever affordable']
};
const chartNames=Object.keys(sc).slice(0,4);
const overs=[...new Set(budget.map(r=>r.over))];overs.forEach(x=>el('over').add(new Option(x+' µs/pixel equiv.',x)));
const caps=[...new Set(budget.map(r=>r.cap))];caps.forEach(x=>el('cap').add(new Option(x+' µs/pixel summed',x)));
el('over').value='0.5';el('cap').value='10';
function svg(tag,attrs,label){
 const n=document.createElementNS('http://www.w3.org/2000/svg',tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(label!==undefined)n.textContent=label;return n;
}
function renderBudget(){
 const over=+el('over').value,cap=+el('cap').value,rows=budget.filter(x=>x.over===over);
 const x=n=>62+n/60*685,y=n=>205-(n-6)/16*169;
 const chart=svg('svg',{viewBox:'0 0 768 251',role:'img','aria-label':'Area error versus maximum additional dwell budget. Values at selected budget appear in the table.'});
 for(const n of [6,10,14,18,22]){
  chart.append(svg('line',{x1:62,x2:747,y1:y(n),y2:y(n),stroke:'#36565b'}),svg('text',{x:53,y:y(n)+5,fill:'#b9cdcb','text-anchor':'end','font-size':14},n));
 }
 for(const n of [0,10,20,40,60])chart.append(svg('text',{x:x(n),y:225,fill:'#b9cdcb','text-anchor':'middle','font-size':14},n));
 chart.append(svg('line',{x1:x(cap),x2:x(cap),y1:33,y2:207,stroke:'#8faead','stroke-dasharray':'3 4'}));
 chart.append(svg('text',{x:62,y:22,fill:'#d3e0de','font-size':15},'Area MAE (pp)'),svg('text',{x:410,y:244,fill:'#b9cdcb','text-anchor':'middle','font-size':14},'Cap: extra µs/pixel summed over four fields'));
 for(const k of chartNames){
  const rr=rows.filter(z=>z.policy===k).sort((a,b)=>a.cap-b.cap);
  const color=sc[k][1];chart.append(svg('polyline',{points:rr.map(z=>x(z.cap)+','+y(z.mae)).join(' '),stroke:color,'stroke-width':2.5,fill:'none','stroke-dasharray':sc[k][2]}));
  const a=rr.find(z=>z.cap===cap);chart.append(svg('circle',{cx:x(a.cap),cy:y(a.mae),r:3.5,fill:color}));
 }
 el('curve').replaceChildren(chart);
 el('series').replaceChildren(...chartNames.map(k=>{const s=document.createElement('span'),i=document.createElement('i');i.style.background=sc[k][1];s.append(i,sc[k][0]);return s;}));
 const here=rows.filter(r=>r.cap===cap);
 const ada=here.find(r=>r.policy==='adaptive'), ns=here.find(r=>r.policy==='no_rescan');
 const diff=ada.mae-ns.mae;
 el('target-text').textContent=Math.abs(diff)<.005?'Here, adaptive and filter-and-stop have the same area error.':`Here, adaptive is ${Math.abs(diff).toFixed(2)} pp ${diff>0?'worse':'better'} than filtering and stopping.`;
 el('budget-rows').replaceChildren(...Object.keys(sc).map(k=>{const r=here.find(z=>z.policy===k),tr=document.createElement('tr');for(const cell of [sc[k][0],r.mae.toFixed(2)+' pp',r.cost.toFixed(2),r.large.toFixed(2)+' / 12']){const td=document.createElement('td');td.textContent=cell;tr.append(td);}return tr;}));
}
el('over').onchange=renderBudget;el('cap').onchange=renderBudget;renderBudget();
