function contextPanel(title,body,button,go){
 const host=document.createElement('section');host.className='panel below';
 host.innerHTML='<div class="row"><h2>'+title+'</h2>'+(button?'<button>'+button+icon('next')+'</button>':'')+'</div>'+body;
 $('app').appendChild(host);if(button)host.querySelector('button').onclick=go
}
function replayContext(){
 let testSplit=paired?'volume':'date',budget=paired?20:25;
 let a=vals(D.bench,{split:testSplit,cap:budget,arm:'agreement'})[0];
 let r=vals(D.graft,{cap:20,reserve})[0];
 let body=paired?'<p>PPO visits the expert setting but leaves it in these four selected examples. Across 40 volumes at the same cap, reserving '+reserve+' images changed PPO’s exact stop rate from <b>'+pct(r.base)+'</b> to <b>'+pct(r.MS)+'</b>. Our primary controller, Agreement, reached <b>'+pct(a.exact)+'</b> exact stops without this add-on.</p>':
 '<p>Agreement stopped exactly in <b>'+pct(a.exact)+'</b> of starts after averaging by volume. Requiring every frame to come from the recorded grid reduced this to <b>'+pct(a.strict)+'</b>. These examples illustrate successes and failures on individual paths.</p>';
 contextPanel('How often does this happen?',body,paired?'Compare finishes':'Inspect volume '+pad(run.v),()=>{split=testSplit;cap=budget;volume=gv='vol_'+pad(run.v);bc=20;br=reserve;tab=paired?'return':'results';metric='exact';change('Benchmarks')})
}
function benchContext(){
 if(tab==='return')return;
 if(tab==='tests'){
 let land=D.landscape,counts=['peak_real','peak_extended'].map(key=>{
 let rows=D.peaks.filter(r=>r.reason===key);return [key==='peak_real'?'Recorded only':'Includes synthetic frames',rows.reduce((s,r)=>s+r.success,0),rows.reduce((s,r)=>s+r.n,0)]});
 contextPanel('What if every move had to improve sharpness?','<p>With the whole grid visible, what fraction of starts have a strictly improving route to the expert setting? Allowing a two-step move can clear a local peak. This calculation ignores the cost of finding that move.</p>'+table(['Score','One step','One or two steps'],land.map(r=>[{fft:'Fourier energy',total:'Multiscale',weak:'Weak axis'}[r.score],pct(r.one),pct(r.two)]))+
 '<h3 style="margin-top:20px">Can a larger budget rescue a miss?</h3><p>After a miss at a strict peak with 25 images, a separate 50-image run can take a different path from the start. The counts include repeated starts and seeds. Three volumes contributed 1,450 of the 1,463 recorded-only recoveries.</p>'+table(['Path and six neighbours','Recovered at 50','Misses at 25'],counts));
 csv.push(...land,...D.peaks);return
 }
 let j=D.joint.find(r=>r.cap===cap);
 if(!j||split==='dual')return;
 let pairedRows=vals(D.groups,{test:split+'_'+cap+'_combined'+cap}).filter(t=>['exact','strict'].includes(t.metric));
 let body=split==='volume'?'<p>Both methods visited the target in '+pct(j.both)+' of matched pairs. In those pairs, Agreement finished correctly '+pct(j.common_ours_rate)+' of the time and PPO finished correctly '+pct(j.common_ppo_rate)+' of the time. This accounts for '+fix(j.common_gain*100)+' of the '+fix(j.exact_gap*100)+' percentage points separating the two controllers. Each start contributes nine dependent seed pairs.</p>':'';
 if(pairedRows.length)body+='<p>Compared with the earlier hybrid, how stable is Agreement’s advantage across '+(split==='date'?'dates':'folds')+'? Each range leaves one group out at a time. These descriptive comparisons reuse recorded data.</p>'+
 table(['Metric','Difference','Groups improved','Leave-one-out range'],pairedRows.map(r=>[r.metric==='exact'?'Exact':'Strict',pp(r.avg),r.positive+' / '+r.n,pp(r.omit_min)+' to '+pp(r.omit_max)]));
 contextPanel(split==='volume'?'Visiting the target and stopping there':'Does the gain hold across dates?',body);
 csv.push(...pairedRows);if(split==='volume')csv.push(j)
}
