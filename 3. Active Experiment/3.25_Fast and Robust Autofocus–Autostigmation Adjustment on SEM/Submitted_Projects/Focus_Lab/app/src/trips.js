function unpack(key,cap){
 const [path,ok,strict,exit,steps]=poses[key][4][cap],v=key.split('/')[0];
 let p=key.split('/')[1].split(',').map(Number),seq=[];
 for(let i=-2;i<path.length;i+=2){
 let b=i<0?62:parseInt(path.slice(i,i+2),16),d=[Math.floor(b/25)-2,Math.floor(b/5)%5-2,b%5-2];
 p=p.map((q,j)=>q+d[j]);let k=v+'/'+p.join(','),t=poses[k],outside=exit&&i===path.length-2;
 seq.push({key:k,p,d,weak:t?.[2],total:t?.[3],ext:!t&&!outside,outside,score:null})
 }
 return {seq,ok,strict,exit,steps}
}
function reviewTrip(start,src){
 let {seq,ok,strict,exit,steps}=unpack(start.key,limit);
 txt('other','Agreement '+(ok?'matched the reference':exit?'exited the margin':'missed the reference')+' in '+seq.length+' requests and '+steps+' grid steps from this start. '+(seq.some(r=>r.ext)?'It used synthetic frames. ':'')+'Date holdout, seed 325.');
 csv.push(...seq.map((r,i)=>({volume:vol,arm:'Agreement',cap:limit,seed:325,...logFields(r,i),exit:+r.outside,exact_stop:ok,strict})));
 $('review').onclick=()=>{
 let panel=document.createElement('dialog');panel.setAttribute('aria-label','Saved Agreement path');panel.className='trip';document.body.appendChild(panel);
 panel.innerHTML='<div class="row"><h2>Agreement · volume '+pad(vol)+'</h2><form method="dialog"><button aria-label="Close path">✕</button></form></div><div class="tripImg"><img alt="Recorded SEM frame"><span></span></div><div class="track">'+btn('tPrev','prev','Previous request')+'<input type="range" id="tRange" min="1" value="1" max="'+seq.length+'" aria-label="Saved controller request">'+btn('tNext','next','Next request')+'</div><div class="row" id="tStep"></div><p id="tCoords"></p><p id="tEnd"></p>';
 panel.onclose=()=>panel.remove();
 let j=0,im=panel.querySelector('img');
 function show(i){
 j=Math.min(seq.length-1,Math.max(i,0));let r=seq[j];$('tRange').value=j+1;$('tNext').disabled=j===seq.length-1;$('tPrev').disabled=j===0;
 im.hidden=r.ext||r.outside;if(!im.hidden)im.src=src(r.key);
 panel.querySelector('.tripImg span').textContent=r.ext?'Synthetic margin · image omitted':r.outside?'Exit · no image':'';
 html('tStep','<strong>Request '+(j+1)+' / '+seq.length+'</strong><span>'+action(r.d)+'</span>');
 txt('tCoords',r.p.map((q,k)=>axes[k]+' '+sign(q)).join(' · '));
 txt('tEnd',j===seq.length-1?(ok?'Exact stop':exit?'Exited the margin':'Missed stop'):correct(r)?'Target visited':'Search in progress')
 }
 $('tPrev').onclick=()=>show(j-1);$('tNext').onclick=()=>show(j+1);$('tRange').oninput=e=>show(+e.target.value-1);
 show(0);panel.showModal()
 }
}
