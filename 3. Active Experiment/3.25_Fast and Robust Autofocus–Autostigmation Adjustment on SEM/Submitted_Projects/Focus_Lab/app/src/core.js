'use strict';
const $=id=>document.getElementById(id), html=(id,s)=>$(id).innerHTML=s,txt=(id,s)=>$(id).textContent=s;
const get=id=>{let v=JSON.parse($(id).textContent);$(id).remove();return v};
const D=get('dataset'),poses=get('poses'),images=get('images');
const glyphs={Replay:'M12 3a9 9 0 1 1-8 5m0-5v5h5m1 0 6 4-6 4z',Tune:'M3 6h5m4 0h9M3 12h11m4 0h3M3 18h3m4 0h11M8 4h4v4H8zM14 10h4v4h-4zM6 16h4v4H6z',Benchmarks:'M4 20V10h3v10zM11 20V4h3v16zM18 20V8h3v12z',Stress:'M2 12h5l3-9 4 18 3-9h5',help:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9 9a3 3 0 1 1 5 2q-2 1-2 3m0 3v.1',download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',zoom:'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',prev:'M15 5l-7 7 7 7',next:'M9 5l7 7-7 7',first:'M6 5v14m12-14-8 7 8 7',last:'M18 5v14M6 5l8 7-8 7',play:'M6 4l13 8-13 8z',pause:'M7 5h3v14H7zM14 5h3v14h-3z',shuffle:'M3 6h3c6 0 6 12 12 12h3m-3-3 3 3-3 3M3 18h3q2 0 4-3m4-6q2-3 4-3h3m-3-3 3 3-3 3',check:'M4 12l5 5L20 6',pin:'M12 2v5m0 10v5M2 12h5m10 0h5M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0'};
const icon=k=>'<svg width="18" height="18" viewBox="0 0 24 24" fill="'+(['play','pause'].includes(k)?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+glyphs[k]+'"/></svg>';
const btn=(id,k,title)=>'<button class="square" id="'+id+'" aria-label="'+title+'" title="'+title+'">'+icon(k)+'</button>';
const pick=(id,label,pairs,current)=>'<label class="picker">'+label+'<select id="'+id+'">'+pairs.map(([v,t])=>'<option value="'+v+'" '+(v==current?'selected':'')+'>'+t+'</option>').join('')+'</select></label>';
const navs={Replay:'Replay',Tune:'Manual tuning',Benchmarks:'Benchmarks',Stress:'Stress tests'};
const vis=(id,fn)=>$(id).onchange=e=>fn(e.target.value);
const pad=n=>String(n).padStart(2,'0'),fix=x=>x==null?'—':Number(x).toFixed(2),pct=x=>x==null?'—':fix(x*100)+'%',sign=x=>x>0?'+'+x:String(x).replace('-','−'),pp=x=>sign(fix(100*x))+' pp';
const axes=['Focus','Stig X','Stig Y'],colors=['#225acf','#05897d','#ae5b13','#8655c0'];
const heading=(title,desc,controls='')=>'<div class="heading"><div><h1>'+title+'</h1><p>'+desc+'</p></div><div class="controls">'+controls+'</div></div>';
const badge=(s,c='')=>'<span class="badge '+c+'">'+s+'</span>';
const table=(fields,rows)=>'<div class="scroll"><table><thead><tr>'+fields.map(t=>'<th scope="col">'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(q=>'<td>'+q+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const legend=names=>'<div class="legend">'+names.map((n,i)=>'<span><i style="background:'+colors[i]+'"></i>'+n+'</span>').join('')+'</div>';
function plot(id,x,lines,sel,title,fn=null,range=null){
 let vals=lines.flat(),mi=range?range[0]:Math.min(...vals),ma=range?range[1]:Math.max(...vals);if(mi===ma){ma++;mi--}
 let X=i=>x.length===1?227:39+372*i/(x.length-1),Y=y=>143-126*(y-mi)/(ma-mi);
 let s='<svg viewBox="0 0 432 174" role="img" aria-label="'+title+'">';
 for(let k=0;k<=3;k++){let y=mi+(ma-mi)*k/3;s+='<path d="M39 '+Y(y)+'H411" stroke="#dce3ed"/><text x="32" text-anchor="end" y="'+(Y(y)+4)+'">'+y.toFixed(ma-mi>10?0:1)+'</text>'}
 x.forEach((v,i)=>{if(x.length<=12||i===0||i===x.length-1||((i+1)%5===0&&i<x.length-2))s+='<text x="'+X(i)+'" y="165" text-anchor="middle">'+v+'</text>'});
 if(sel>=0)s+='<path d="M'+X(sel)+' 10V146" stroke="#768599" stroke-dasharray="4,3"/>';
 lines.forEach((line,j)=>{s+='<polyline stroke="'+colors[j]+'" points="'+line.map((v,i)=>X(i)+','+Y(v)).join(' ')+'" stroke-width="2.6" stroke-linejoin="round" fill="none"/>';
 line.forEach((v,i)=>{if(i===sel||x.length<=12)s+='<circle cx="'+X(i)+'" cy="'+Y(v)+'" r="'+(i===sel?5:3.2)+'" fill="'+colors[j]+'" stroke="white" stroke-width="1.3"/>'})});
 x.forEach((v,i)=>{let w=372/Math.max(1,x.length-1);s+='<rect data-sel="'+i+'" x="'+(X(i)-w/2)+'" y="0" height="174" width="'+w+'" fill="transparent"><title>'+v+' · '+lines.map(l=>fix(l[i])).join(' / ')+'</title></rect>'});
 html(id,s+'</svg>');$(id).onclick=e=>{let i=e.target.dataset.sel;if(i!=null&&fn)fn(+i)};$(id).style.cursor=fn?'pointer':'default'
}
function segments(id,values,selected){return '<div class="seg" id="'+id+'">'+values.map(([k,label])=>'<button data-k="'+k+'" aria-pressed="'+(k==selected)+'">'+label+'</button>').join('')+'</div>'}
function wire(id,fn){$(id).onclick=e=>{const b=e.target.closest('button');if(b){fn(b.dataset.k);$(id)?.querySelector('[data-k="'+b.dataset.k+'"]')?.focus({preventScroll:true})}}}
let active='Replay',csv=[],fileName='',noteTimer;
function notify(msg){txt('toast',msg);clearTimeout(noteTimer);noteTimer=setTimeout(()=>txt('toast',''),3500)}
function download(){
 if(!csv.length)return;
 let keys=[...new Set(csv.flatMap(r=>Object.keys(r)))],quote=x=>'"'+String(x??'').replaceAll('"','""')+'"';
 let s=[keys.join(','),...csv.map(r=>keys.map(k=>quote(r[k])).join(','))].join('\r\n');
 let a=document.createElement('a');a.download='Focus-Lab-'+fileName+'.csv';a.href=URL.createObjectURL(new Blob([s],{type:'text/csv;charset=utf-8'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);notify('CSV prepared · '+csv.length+' rows')
}
function imageTile(id){return '<div class="tile"><button id="'+id+'" class="photo"><img alt=""><span class="mark"></span><span class="expand">'+icon('zoom')+'</span><span class="origin"></span></button><div class="under"></div></div>'}
function photo(id,url,title,source,caption){
 let b=$(id),im=b.querySelector('img');if(im.getAttribute('src')!==url)im.src=url;im.alt=title+' · '+source;
 b.querySelector('.mark').textContent=title;b.querySelector('.origin').textContent=source;b.querySelector('.origin').classList.toggle('warn',source.includes('Synthetic'));b.nextElementSibling.innerHTML=caption;
 b.setAttribute('aria-label','Enlarge '+im.alt);b.onclick=()=>{txt('caption',im.alt);$('detail').src=url;$('detail').className='';txt('zoom','2×');$('light').showModal()}
}
const pic=k=>'data:image/png;base64,'+images[k];
const action=d=>d.some(Boolean)?d.map((v,i)=>v?axes[i]+' '+sign(v):'').filter(Boolean).join(' · '):'Initial image';
const correct=f=>f.p.every(x=>x===0);
const travel=frames=>frames.reduce((n,f)=>n+f.d.reduce((m,v)=>m+Math.abs(v),0),0);
const logFields=(f,i)=>({image:i+1,z:f.p[0],x:f.p[1],y:f.p[2],dz:f.d[0],dx:f.d[1],dy:f.d[2],weak:f.weak,multiscale:f.total,synthetic:f.ext?1:0,model_score:f.score});

