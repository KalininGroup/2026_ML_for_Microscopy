let which='p32',reserve=4,compare=false,at=0,clock=null,rate=1,run,paired,base,frames,len;
const kind={success:'Exact stop',ratio:'False confidence',peak:'Local peak',depart:'Left the target',long:'Late success',fast:'Early stop',rescue:'Experimental rescue'};
function pause(){clearInterval(clock);clock=null;if($('play')){html('play',icon('play')+'Play');$('play').setAttribute('aria-label','Play')}}
function replay(end=false){
 pause();paired=which[0]==='p';run=paired?D.pairs[which.slice(1)]:D.cases[+which];base=paired?run.ppo:null;
 let branch=paired?run.variants[reserve]:run;
 frames=branch.frames;len=paired&&compare?base.frames.length:frames.length;
 let opts=[32,15,10,35].map(v=>['p'+v,'Vol. '+v+' · PPO return']).concat(D.cases.map((c,i)=>[i,'Vol. '+pad(c.v)+' · '+kind[c.how]]));
 let mode=paired?'PPO + return':run.how==='rescue'?'Rescue variant':'Agreement';
 let controls=pick('case','Example',opts,which)+(paired?pick('reserve','Return budget',[[4,'4 images · primary'],[2,'2 images'],[6,'6 images']],reserve):'');
 html('app',heading('Controller replay','Follow the search for the expert focus and stigmation settings.',controls)+
 '<div class="workspace"><section class="panel viewer"><div class="row"><h2>Volume '+pad(run.v)+'</h2><span class="muted meta">'+run.date+'</span>'+
 (paired?segments('compare',[[0,'Start vs current'],[1,'PPO vs return']],+compare):badge(mode))+'</div>'+
 '<div class="photos">'+imageTile('left')+imageTile('right')+'</div>'+
 '<div class="track"><input type="range" min="1" max="'+len+'" id="slider" aria-label="Image request"><strong id="counter"></strong></div>'+
 '<div class="row playback">'+btn('first','first','First image')+btn('prev','prev','Previous image')+'<button class="primary" id="play"></button>'+btn('next','next','Next image')+btn('last','last','Last image')+
 '<select id="speed" aria-label="Playback speed">'+[.5,1,2,4].map(v=>'<option value="'+v+'">'+v+'×</option>').join('')+'</select></div>'+
 '<div class="jumps" id="jumps"></div></section><aside>'+
 '<section class="panel"><div class="row"><h2>'+mode+'</h2><span id="state"></span></div><div class="coords" id="coords"></div><div class="row muted" id="move"></div></section>'+
 '<section class="panel"><div class="row"><h2>Image sharpness</h2><small>Log score</small></div><div class="chart" id="trace"></div><div id="signals"></div></section>'+
 '<section class="panel note" id="insight"></section></aside></div>'+
 '<div class="footnote">SEM-FASTGym · '+(paired?'Author volume folds · PPO seed 0 · 20-image cap · Selected recoveries':'Date holdout · Seed 325 · 25-image cap · Selected examples')+'. Offsets show grid steps from the reference. The controller cannot see them.</div>');
 vis('case',v=>{which=v;at=0;replay()});
 if(paired){wire('compare',k=>{compare=!!+k;replay(at===len-1)});vis('reserve',v=>{reserve=+v;replay(at===len-1)})}
 $('speed').value=rate;vis('speed',v=>{rate=+v;if(clock){pause();toggle()}});
 $('slider').oninput=e=>jump(+e.target.value-1);
 for(let [k,d]of Object.entries({first:-100,prev:-1,next:1,last:100}))$(k).onclick=()=>jump(at+d);
 $('play').onclick=toggle;
 let firstVisit=frames.findIndex(correct);
 let links=[[0,'Start'],[firstVisit,'First visit'],[paired?19-reserve:(run.cert||0)-1,paired?'Cutoff':run.how==='rescue'?'Last probe':'Stop test'],[frames.length-1,'Finish']];
 html('jumps',links.filter(([i])=>i>=0).map(([i,s])=>'<button data-j="'+i+'">'+s+' <b>'+pad(i+1)+'</b></button>').join(''));
 $('jumps').onclick=e=>{let b=e.target.closest('button');if(b)jump(+b.dataset.j)};
 fileName='replay-vol-'+run.v+'-'+(paired?'reserve-'+reserve:run.how);
 csv=(paired?[['PPO',base],[mode,branch]]:[[mode,branch]]).flatMap(([arm,path])=>path.frames.map((f,i)=>({volume:run.v,date:run.date,arm,seed:paired?0:325,cap:paired?20:25,reserve:paired?reserve:null,...logFields(f,i),exact_stop:path.exact,strict:path.strict})));
 jump(end?len-1:at);replayContext()
}
function jump(i){pause();draw(i)}
function toggle(){
 if(clock)return pause();
 if(at===len-1)draw(0);
 html('play',icon('pause')+'Pause');$('play').setAttribute('aria-label','Pause');clock=setInterval(()=>draw(at+1),760/rate)
}
function draw(i){
 at=Math.min(len-1,Math.max(0,i));let j=Math.min(at,frames.length-1),f=frames[j],done=j===frames.length-1,vs=paired&&compare;
 let a=vs?base.frames[Math.min(at,base.frames.length-1)]:frames[0],right=paired?'PPO + return':run.how==='rescue'?'Rescue':'Agreement';
 let origin=t=>t.ext?'Synthetic margin':'Recorded SEM',cap=(t,n,s)=>'<span>Image '+pad(n)+'</span><strong>'+s+'</strong>';
 photo('left',pic(a.key),vs?'PPO':'Start',origin(a),cap(a,vs?Math.min(at+1,base.frames.length):1,vs&&at===len-1?'Missed stop':vs&&correct(a)?'Target visited':vs?action(a.d):'Initial setting'));
 photo('right',pic(f.key),right,origin(f),cap(f,j+1,done?(correct(f)?'Exact stop':'Missed stop'):correct(f)?'Target visited':action(f.d)));
 $('slider').value=at+1;txt('counter',pad(at+1)+' / '+len);
 $('first').disabled=$('prev').disabled=at===0;$('next').disabled=$('last').disabled=at===len-1;
 document.querySelectorAll('#jumps button').forEach(b=>b.classList.toggle('on',+b.dataset.j===j));
 html('state',badge(done?correct(f)?'Exact stop':'Missed stop':correct(f)?'Target visited':'Searching',correct(f)?'green':done?'amber':''));
 html('coords',f.p.map((q,k)=>'<div><small>'+axes[k]+'</small><b class="'+(!q?'good':'')+'">'+sign(q)+'</b></div>').join(''));
 html('move','<span>'+action(f.d)+'</span><span>'+travel(frames.slice(0,j+1))+' steps travelled</span>');
 plot('trace',frames.map((_,k)=>k+1),['total','weak'].map(k=>frames.map(t=>t[k])),j,'Log sharpness by image number',jump);
 html('signals',legend(['Multiscale <b>'+fix(f.total)+'</b>','Weak axis <b>'+fix(f.weak)+'</b>']));
 let title='Reading the image',info='Only the micrographs and past moves guide the search. Look for changes in both sharpness scores.',extra='';
 if(paired){
 let cut=20-reserve,best=frames.slice(0,cut).reduce((a,b)=>a.total>=b.total?a:b);
 let bestIndex=frames.indexOf(best)+1;
 title=done?'Where the paths split':j+1>=cut?'Return decision':correct(f)?'At the expert setting':'Following PPO';
 info= j+1<cut?'Both paths follow the same policy through image '+cut+'. PPO must decide when to stop without seeing the offsets.':
 'At image '+cut+', the rule checks whether it can revisit the best score so far (image '+bestIndex+'). '+(frames.length===cut?'It stays at the current setting.':'It uses '+(frames.length-cut)+' more '+(frames.length-cut===1?'image':'images')+' to return.');
 if(done)extra='PPO misses at image '+base.frames.length+'. The return path stops at '+frames.length+(j<at?' and stays on screen.':'.');
 else if(correct(f))extra='A visit counts here. Exact success still depends on the final stop.';
 }else{
 if(done){title=correct(f)?'Matched all three axes':'Why this stop failed';info=correct(f)?'This run stops at the reference after '+frames.length+' images.':run.how==='depart'?'The controller visited the expert setting, then refined away from it.':run.how==='ratio'?'A false agreement between scores also triggered the ratio test at image '+run.cert+'. A synthetic neighbour entered the comparison.':'The weak-axis score beats its six immediate neighbours at a setting away from the reference.'}
 if(correct(f)&&!done){title='Target visited';info='The controller still has to decide whether to stop. The expert setting is hidden.'}
 if(run.how==='rescue'){title='Experimental rescue';info='The extra move reaches the reference on this path. Gains clustered on one date, so we kept the original controller.'}
 if(run.cert===j+1&&run.how==='ratio'){title='False confidence';info='The ratio rule would stop at the wrong setting here. The agreement controller continues.'}
 if(run.cert===j+1&&run.how==='fast'){title='An earlier stop was possible';info='The learned rule saves '+(frames.length-j-1)+' requests here. All its early stops in this test came from volume 15.'}
 if(run.how!=='rescue')extra=f.score==null?'The experimental model starts scoring at image 8.':'Experimental score '+f.score.toFixed(3)+' · Early stop threshold 0.98. This score is uncalibrated.';
 }
 html('insight','<h3>'+title+'</h3><p>'+info+'</p>'+(extra?'<p>'+extra+'</p>':'')+(vs?'<p>PPO offsets · '+a.p.map((q,k)=>axes[k]+' '+sign(q)).join(' · ')+'</p>':''));
 if(at===len-1)pause()
}

