let site=5,field='paper',noise='paired',findex=5;
const simnames={full:'Full frame',repeat:'Timed repeat',random:'Random repeat',discard:'Discard repeat',short:'Shorter search',noise:'Noise correction',clip:'Lower gain',tiles:'Tile median',pooled:'Pool revisits'};
function stress(){
 let lines=D.sweep[site].map(set=>set.map(v=>100*v/Math.max(...set))),x=lines[0].map((v,i)=>(i-5)*3),peaks=lines.map(a=>x[a.indexOf(Math.max(...a))]);
 let rows=vals(D[noise],{group:field}),n=field==='paper'?64:56;
 let ctrl=pick('field','Simulated surface',[['paper','Paper'],['other','Other surfaces']],field)+pick('noise','Noise sequence',[['paired','Matched'],['sim','Original']],noise);
 html('app',heading('Stress tests','EDMORE simulation · 120 starts across 15 sites on eight reused models.',ctrl)+
 '<div class="workspace"><section class="panel"><div class="row"><h2>One more image or one more move?</h2>'+badge('Simulation','amber')+'</div><p>Classical search · 25-image cap · '+n+' starts. Reserving an image for a repeat shortens the search.</p>'+
 table(['Method','Exact','Reached','Mean images','Steps'],Object.keys(simnames).flatMap(k=>{let r=rows.find(a=>a.arm===k);return r?[[simnames[k],r.exact+'/'+n,r.visited+'/'+n,fix(r.images),fix(r.travel)]]:[]}))+
 '<p>'+(noise==='paired'?'The repeat uses separate noise so later moves see matched noise. Five methods were replayed under this control.':'The original repeat shifts the noise sequence for later acquisitions.')+' On paper, timed repeats produced 10 exact stops versus 11 for full search.</p></section>'+
 '<aside><section class="panel"><div class="row"><h2>Focus sweep</h2>'+pick('site','Paper field',D.sweep.map((v,i)=>[i,i]),site)+'</div><p>Earlier clean simulation with stigmation corrected. Each curve peaks at 100% of its own maximum.</p><div id="sweep" class="chart"></div>'+legend(['Variable depth','Fixed depth'])+
 '<div class="track"><input id="foc" aria-label="Focus offset index" type="range" min="0" max="10" value="'+findex+'"><strong id="offset"></strong></div><p id="read"></p></section>'+
 '<section class="panel note"><h3>Does sharpness peak at zero?</h3><p>Variable depth peaks at '+sign(peaks[0])+' µm. Fixed depth peaks at '+sign(peaks[1])+' µm. The nominal focus is 0 µm. A peak at the edge might lie outside the sweep.</p></section></aside></div>'+
 '<p class="footnote">These stress tests isolate optical failure modes. They cannot establish controller accuracy on new physical specimens.</p>');
 function show(i){findex=i;plot('sweep',x,lines,i,'Relative sharpness by focus offset in micrometres',show,[0,100]);$('foc').value=i;txt('offset',sign(x[i])+' µm');txt('read','Variable depth '+fix(lines[0][i])+'% · Fixed depth '+fix(lines[1][i])+'%')}
 show(findex);$('foc').oninput=e=>show(+e.target.value);vis('site',v=>{site=+v;stress()});vis('field',v=>{field=v;stress()});vis('noise',v=>{noise=v;stress()});
 csv=[...rows.map(r=>({...r,noise,starts:n})),...x.map((focus_um,i)=>({site,focus_um,variable_pct:lines[0][i],fixed_pct:lines[1][i]}))];fileName='simulation-'+field+'-'+noise+'-site-'+site
}
