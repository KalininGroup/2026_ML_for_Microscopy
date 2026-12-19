let vol=10,limit=25,historyM=[],stopped=false,pool={},bankKeys={},trial=0,loading=false;
for(let key of Object.keys(poses))(bankKeys[key.split('/')[0]]??=[]).push(key);
function begin(same=false){
 trial++;let list=bankKeys[vol],key=same&&historyM.length?historyM[0].key:null;
 if(!key){do key=list[Math.floor(Math.random()*list.length)];while(key.endsWith('/0,0,0')||key===historyM[0]?.key)}
 stopped=false;historyM=[];take(key,[0,0,0])
}
function take(key,d){
 if(stopped||!poses[key]||loading)return;
 let [,hash,weak,total]=poses[key];historyM.push({key,p:key.split('/')[1].split(',').map(Number),d,weak,total,hash,ext:false});stopped=historyM.length>=limit;
 if(active==='Tune')manual()
}
function manual(){
 pause();if(!historyM.length)return begin();
 let n=historyM.length,f=historyM[n-1],s=historyM[0],src=k=>vol===10?pic(k):pool[k],keyFor=(i,d)=>vol+'/'+f.p.map((q,j)=>q+(i===j?d:0)).join(',');
 let body=axes.map((name,i)=>'<div class="axis"><b>'+name+'</b>'+[-2,-1,1,2].map(d=>'<button data-axis="'+i+'" data-step="'+d+'" aria-label="'+name+' '+sign(d)+'" '+(stopped||!poses[keyFor(i,d)]?'disabled':'')+'>'+sign(d)+'</button>').join('')+'</div>').join('');
 let result=stopped?'<div class="notice"><h3>'+(correct(f)?'Exact stop':'Off target')+' · '+n+' images</h3><p>Final offsets in grid steps &nbsp; '+axes.map((a,i)=>a+' '+sign(f.p[i])).join(' · ')+'</p>'+
 '<p id="other"></p><button id="review">Inspect Agreement path</button></div>':'';
 let controls=pick('manualCap','Image cap',[[20,20],[25,25]],limit)+'<button id="restart">Retry start</button><button class="primary" id="new">'+icon('shuffle')+'New start</button>';
 html('app',heading('Manual tuning','Adjust one axis at a time. Stop when the image looks sharpest.',controls)+
 '<div class="workspace"><section class="panel viewer"><div class="row"><h2>Volume '+pad(vol)+'</h2>'+badge('Recorded grid','green')+'<span class="push">Image <b>'+n+' / '+limit+'</b></span></div><div class="photos">'+imageTile('mStart')+imageTile('mNow')+'</div>'+
 '<div class="meter"><div style="width:'+n/limit*100+'%"></div></div><div class="row"><b>'+travel(historyM)+' grid steps</b><span class="muted push">'+(stopped?'Trial complete':(limit-n)+' images remaining')+'</span></div>'+result+
 '</section><aside><section class="panel"><div class="row"><h2>Grid controls</h2><small>Steps per image</small></div><div id="steps">'+body+'</div><button class="primary wide" id="stop" '+(stopped?'disabled':'')+'>'+icon('pin')+(stopped?'Stopped':'Stop and score')+'</button></section>'+
 '<section class="panel"><h2>Sharpness history</h2><div class="chart" id="mPlot"></div>'+legend(['Multiscale <b>'+fix(f.total)+'</b>','Weak axis <b>'+fix(f.weak)+'</b>'])+'</section></aside></div>'+
 '<section class="panel below"><div class="row"><h2>Acquisition log</h2><span class="muted push">'+(stopped?'Reference offsets shown':'Offsets hidden until stop')+'</span></div>'+table(['Image','Move','Multiscale','Weak axis','Focus','Stig X','Stig Y'],historyM.map((r,i)=>[i+1,action(r.d),fix(r.total),fix(r.weak),...(stopped?r.p.map(sign):['—','—','—'])]).reverse())+'</section>'+
 '<section class="panel below"><h2>Use another recorded volume</h2><p>All 343 settings of volume 10 are built in. Choose a complete original SEM-FASTGym vol_01 to vol_40 folder to start a new trial. Each PNG must match its SHA-256 digest. Files stay on this device.</p><div class="controls"><input type="file" id="local" webkitdirectory multiple aria-label="Select a SEM-FASTGym volume folder">'+(vol!==10?'<button id="builtin">Use volume 10</button>':'')+'</div><p role="status" id="loadMsg"></p></section>'+
 '<p class="footnote">Every move costs one image, including a return. You cannot leave the recorded grid. Changing the cap restarts the trial at the same setting. This practice mode reuses measured images and cannot control a microscope.</p>');
 photo('mStart',src(s.key),'Start','Recorded SEM','<span>Image 01</span><strong>Initial setting</strong>');
 photo('mNow',src(f.key),'Current','Recorded SEM','<span>Image '+pad(n)+'</span><strong>'+action(f.d)+'</strong>');
 plot('mPlot',historyM.map((_,i)=>i+1),['total','weak'].map(k=>historyM.map(r=>r[k])),n-1,'Sharpness for every acquired frame');
 $('steps').onclick=e=>{let b=e.target.closest('button');if(!b||loading)return;let i=+b.dataset.axis,d=+b.dataset.step;take(keyFor(i,d),axes.map((_,j)=>j===i?d:0));let next=document.querySelector('[data-axis="'+i+'"][data-step="'+d+'"]');(next.disabled?$('stop'):next).focus({preventScroll:true})};
 $('new').onclick=()=>begin();$('restart').onclick=()=>begin(true);$('stop').onclick=()=>{stopped=true;manual()};
 vis('manualCap',v=>{limit=+v;begin(true)});$('local').onchange=loadVolume;
 if($('builtin'))$('builtin').onclick=()=>{dropPool();vol=10;begin()};
 if(loading)lockTrial();
 csv=historyM.map((r,i)=>{let item={volume:vol,arm:'Manual',cap:limit,...logFields(r,i)};if(!stopped){delete item.x;delete item.y;delete item.z}else item.exact_stop=+correct(f);return item});fileName='practice-vol-'+vol+'-trial-'+trial;
 if(stopped)reviewTrip(s,src)
}
function lockTrial(){for(let b of document.querySelectorAll('#steps button,#manualCap,#restart,#stop,#local,#builtin,#new'))b.disabled=true;txt('loadMsg','Checking local images…')}
function dropPool(){Object.values(pool).forEach(url=>URL.revokeObjectURL(url));pool={}}
async function loadVolume(e){
 if(loading)return;let files=Array.from(e.target.files);if(!files.length)return;
 let match=/^vol_(\d{2})$/i.exec(files[0].webkitRelativePath.split('/')[0]),v=match&&+match[1],list=bankKeys[v],temp={};
 loading=true;lockTrial();let message;
 try{
 if(!list)throw Error('Choose a single volume folder such as vol_10.');
 if(!window.crypto?.subtle)throw Error('This browser cannot verify local files. Try Edge.');
 let lookup=new Map(files.filter(f=>f.webkitRelativePath.split('/').length===2).map(f=>[f.name,f]));
 for(let [i,k]of list.entries()){
 let [name,hash]=poses[k],file=lookup.get(name);if(!file)throw Error('Missing '+name+'. The previous trial is unchanged.');
 let digest=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());if(Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('')!==hash)throw Error('Checksum mismatch for '+name+'. The previous trial is unchanged.');
 if(v!==10)temp[k]=URL.createObjectURL(file);
 if(i%20===0&&$('loadMsg'))txt('loadMsg','Checked '+i+' / '+list.length+' images')
 }
 dropPool();pool=temp;vol=v;loading=false;begin();message='Verified '+list.length+' images for volume '+pad(v)+'.'
 }catch(err){Object.values(temp).forEach(url=>URL.revokeObjectURL(url));loading=false;if(active==='Tune')manual();message=err.message}
 if($('loadMsg'))txt('loadMsg',message);notify(message)
}

