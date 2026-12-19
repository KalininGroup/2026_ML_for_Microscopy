let split='volume',cap=20,metric='exact',volume='',tab='results',bc=20,br=4,gv='';
const methods={agreement:'Agreement',combined:'Earlier hybrid',plain:'Classical',ppo:'PPO',early:'Early stop',ratio:'Ratio',bracket:'Bracket',curve:'Curve',motion:'Motion',signal:'Signal'};
const units={exact:'Exact stops (%)',strict:'Strict stops (%)',requests:'Mean images',travel:'Travel (steps)',exit:'Exits (%)'};
const vals=(rows,test)=>rows.filter(r=>Object.keys(test).every(k=>r[k]===test[k]));
const grid=(rows,id,field,selected,cb)=>{
 let sorted=rows.slice().sort((a,b)=>a[field]-b[field]);
 html(id,'<div class="blocks">'+sorted.map(r=>'<button data-v="'+r.v+'" aria-label="Volume '+r.v.slice(-2)+' · '+pct(r[field])+'" title="'+pct(r[field])+'" aria-pressed="'+(r.v===selected)+'" style="--level:'+Math.max(0,Math.min(100,r[field]*100))+'%">'+r.v.slice(-2)+'</button>').join('')+'</div>');
 $(id).onclick=e=>{let v=e.target.dataset.v;if(v){cb(v);$(id).querySelector('[data-v="'+v+'"]').focus({preventScroll:true})}}
};
const kpis=items=>'<div class="kpis">'+items.map(([t,v,d])=>'<div><small>'+t+'</small><strong>'+v+'</strong><span>'+d+'</span></div>').join('')+'</div>';
function benchmarks(){
 let controls=segments('bTabs',[['results','Controllers'],['return','PPO return'],['tests','Ablations']],tab);
 html('app',heading('Benchmarks','Compare saved runs at matched image budgets.',controls)+'<div id="bench"></div>');
 wire('bTabs',s=>{tab=s;benchmarks()});
 if(tab==='return')return graft();
 if(tab==='tests'){ablations();benchContext();return}
 let rows=vals(D.bench,{split}),caps=[...new Set(rows.map(r=>r.cap))].sort((a,b)=>a-b);
 if(!caps.includes(cap))cap=25;
 let here=vals(rows,{cap}),find=(a,c=cap)=>rows.find(r=>r.arm===a&&r.cap===c);
 let methodsHere=Object.keys(methods).filter(a=>find(a)),lines=methodsHere.filter(k=>['agreement','combined','plain','ppo'].includes(k));
 let per=vals(D.vol,{split,cap}),ours=vals(per,{arm:'agreement'}).sort((a,b)=>a.exact-b.exact);
 if(!ours.some(r=>r.v===volume))volume=ours[0].v;
 let a=find('agreement'),p=find('ppo'),v=ours.find(r=>r.v===volume),showSeen=a.seen!=null;
 let many=split!=='dual'&&[20,25].includes(cap);
 let tr=r=>[methods[r.arm],pct(r.exact),pct(r.strict),...(showSeen?[pct(r.seen)]:[]),fix(r.requests),fix(r.travel),pct(r.exit)];
 let cols=['Controller','Exact','Strict',...(showSeen?['Reached']:[]),'Images','Steps','Exit'];
 let info=split==='volume'?'Authors’ five volume folds. PPO must issue STOP.':'PPO used other folds and is omitted.';
 html('bench','<div class="filters">'+pick('split','Held out',[['volume','Volume'],['date','Date'],['dual','Date + magnification']],split)+pick('cap','Image cap',caps.map(k=>[k,k]),cap)+pick('metric','Chart metric',Object.entries(units),metric)+'<span class="push">'+ours.length+' volumes · equal weight</span></div>'+
 kpis([['Exact stops',pct(a.exact),'Agreement'],['Strict stops',pct(a.strict),'No synthetic frames'],['Mean images',fix(a.requests),'Cap of '+cap],[p?'PPO exact':'Classical exact',pct((p||find('plain')).exact),pp(a.exact-(p||find('plain')).exact)+' for Agreement']])+
 '<div class="workspace"><section class="panel"><h2>Controller comparison</h2>'+table(cols,lines.map(k=>tr(find(k))))+'<p>'+info+' '+(many?'Learned hybrids use three seeds.':'Learned hybrids use seed 325.')+' Exact requires matching all three axes at STOP. Reached counts any visit.</p></section>'+
 '<section class="panel"><h2>'+units[metric]+'</h2><div class="chart" id="trend"></div>'+legend(lines.map(k=>methods[k]))+'<p>'+(caps.length===1?'Only the 25-image cap was tested.':'Select a point to change the image cap.')+'</p></section></div>'+
 '<section class="panel below"><div class="row"><h2>Inspect a volume</h2><small>By Agreement exact rate, low to high</small></div><div id="blocks"></div><h3>Volume '+volume.slice(-2)+' · '+v.date+'</h3>'+table(cols,lines.map(k=>tr(per.find(r=>r.arm===k&&r.v===volume))))+'</section>'+
 '<details class="panel below"><summary>Experimental stopping rules</summary>'+table(['Rule','Exact','Strict','Mean images','Issued'],methodsHere.filter(k=>!lines.includes(k)).map(k=>{let r=find(k);return [methods[k],pct(r.exact),pct(r.strict),fix(r.requests),pct(r.issued)]}))+'<p>Issued counts paths where the rule activated. Otherwise the controller continued. These earlier tests used their original seed coverage. A dash means a metric was unavailable.</p></details>'+
 '<p class="footnote">The full grid contains 25,346 starts. The joint holdout covers 33 eligible volumes. Results describe these recordings. Training and evaluation can include different views of the same specimen. Travel is measured in grid steps. pp means percentage points.</p>');
 vis('split',v=>{split=v;volume='';benchmarks()});vis('cap',v=>{cap=+v;benchmarks()});vis('metric',v=>{metric=v;benchmarks()});
 let perc=!['requests','travel'].includes(metric);
 plot('trend',caps,lines.map(k=>caps.map(c=>find(k,c)[metric]*(perc?100:1))),caps.indexOf(cap),units[metric]+' by budget',i=>{cap=caps[i];benchmarks()},perc&&metric!=='exit'?[0,100]:null);
 grid(ours,'blocks','exact',volume,v=>{volume=v;benchmarks()});
 fileName=split+'-'+cap;csv=here.concat(per);benchContext()
}
function graft(){
 let set={cap:bc,reserve:br},r=vals(D.graft,set)[0],ctrl=vals(D.stay,set)[0],rows=vals(D.gv,set);
 if(!gv)gv=rows.slice().sort((a,b)=>a.exact_gain-b.exact_gain)[0].v;
 let v=rows.find(a=>a.v===gv),ref=vals(D.bench,{split:'volume',cap:bc,arm:'agreement'})[0];
 let opts=pick('gcap','Image cap',[[20,20],[25,25]],bc)+pick('gres','Return budget',[[4,'4 · primary'],[2,'2 · sensitivity'],[6,'6 · sensitivity']],br);
 html('bench','<div class="filters">'+opts+'<span class="push">Volume folds · 40 volumes · 3 seeds</span></div>'+
 kpis([['PPO',pct(r.base),'Exact stops'],['PPO + return',pct(r.MS),pp(r.MS-r.base)+' vs PPO'],['Strict stops',pct(r.MS_strict),pct(r.base_strict)+' for PPO'],['Mean images',fix(r.cost),fix(r.base_cost)+' for PPO']])+
 '<div class="workspace"><section class="panel"><h2>Which finish works?</h2>'+table(['Policy','Exact','Strict','Images'],[['PPO',pct(r.base),pct(r.base_strict),fix(r.base_cost)],['Stay at cutoff',pct(ctrl.stay),'—',fix(ctrl.stay_cost)],['Random equal-cost return',pct(r.equal_cost),'—','Matched'],['Multiscale return',pct(r.MS),pct(r.MS_strict),fix(r.cost)],['Agreement',pct(ref.exact),pct(ref.strict),fix(ref.requests)]])+
 '<p>After '+(bc-br)+' images, the return rule chooses the best multiscale score seen so far if the remaining moves suffice. It respects earlier stops and exits. Each return step costs an image. The random control samples a visited setting with the same return cost.</p></section>'+
 '<section class="panel"><h2>Cost of reserving images</h2><div class="chart" id="rPlot"></div>'+legend(['PPO + return','PPO'])+'<p>Exact stops (%) by reserved images. The main test reserved four. Two worked best here, with some individual losses.</p></section></div>'+
 '<section class="panel below"><h2>'+r.gain_positive+' of 40 volumes improved on PPO</h2><p>Select a volume, ordered by gain. The comparison uses the mean across seeds.</p><div id="gb"></div><h3>Volume '+gv.slice(-2)+' · '+v.date+'</h3>'+table(['PPO','With return','Change','Random','New wins','New losses'],[[pct(v.base),pct(v.MS),pp(v.exact_gain),pct(v.equal_cost),pct(v.wins),pct(v.losses)]])+'</section>'+
 '<p class="footnote">The return rule adds a multiscale score to PPO’s information and changes the trajectory. The benchmark cannot isolate the effect of STOP alone. Dashes indicate unreported values. Gains are in percentage points.</p>');
 let seq=vals(D.graft,{cap:bc}).sort((a,b)=>a.reserve-b.reserve);
 plot('rPlot',seq.map(x=>x.reserve),['MS','base'].map(k=>seq.map(x=>100*x[k])),seq.findIndex(x=>x.reserve===br),'Return accuracy by reserve',i=>{br=seq[i].reserve;benchmarks()},[0,100]);
 vis('gcap',v=>{bc=+v;benchmarks()});vis('gres',v=>{br=+v;benchmarks()});grid(rows,'gb','exact_gain',gv,v=>{gv=v;benchmarks()});fileName='PPO-'+bc+'-reserve-'+br;csv=[{...r,stay:ctrl.stay,stay_cost:ctrl.stay_cost},...rows]
}
function ablations(){
 const labels={m111:'Agreement',m000:'Remove all three',m011:'Remove late trip',m101:'Remove focus probe',m110:'Remove final return',no_jump:'Remove learned jump',no_gate:'Remove sign check',rescue:'Directional rescue'};
 let a=D.abl.find(r=>r.variant==='m111');
 html('bench','<section class="panel"><h2>What changes the result?</h2><p>Date holdout · 25 images · 3 seeds. Changes are relative to Agreement. Components interact, so their effects cannot be added.</p>'+
 table(['Variant','Exact','Difference','Strict','Images','Exits'],D.abl.slice().sort((x,y)=>y.exact-x.exact).map(r=>[labels[r.variant]||r.variant,pct(r.exact),pp(r.exact-a.exact),pct(r.strict),fix(r.requests),pct(r.exit)]))+
 '<p>Each m code switches the late trip, focus probe and final return on (1) or off (0), in that order. The rescue probe recovered 420 paths on one acquisition date. Only one of five difficult volumes improved. The frozen controller excludes this probe.</p></section>'+
 '<details class="panel below"><summary>Additional grouped refits</summary>'+table(['Held out','Group','Controller','Exact','Strict','Images'],D.refit.map(r=>[r.split==='mag'?'Magnification':'Block',r.group,methods[r.arm],pct(r.exact),pct(r.strict),fix(r.requests)]))+'</details>'+
 '<details class="panel below"><summary>Reduced baseline study · 480 starts</summary><p>Some methods used limited tuning or training. The comparisons below cannot rank fully trained methods. Charged cost includes confirmation of a final move when needed.</p>'+table(['Method','Native','Charged exact','Strict','Mean cost'],D.pilots.map(r=>[methods[r.name]||r.name.replaceAll('_',' '),pct(r.native),pct(r.exact),pct(r.strict),fix(r.charged)]))+'</details>');
 csv=[...D.abl,...D.refit,...D.pilots];fileName='ablations-and-controls'
}

