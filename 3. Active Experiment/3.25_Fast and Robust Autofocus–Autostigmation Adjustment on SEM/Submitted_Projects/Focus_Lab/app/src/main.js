const nav=document.querySelector('nav');
nav.innerHTML=Object.entries(navs).map(([k,s])=>'<button data-nav="'+k+'">'+icon(k)+s+'</button>').join('');
function change(k){
 pause();active=k;
 for(let b of nav.children)b.setAttribute('aria-pressed',String(b.dataset.nav===k));
 ({Replay:replay,Tune:manual,Benchmarks:benchmarks,Stress:stress})[k]();
 window.scrollTo(0,0)
}
nav.onclick=e=>{let b=e.target.closest('button');if(b)change(b.dataset.nav)};
html('help',icon('help')+'<span>Guide</span>');html('export',icon('download')+'<span>Export CSV</span>');txt('digest',D.digest);
$('help').onclick=()=>{pause();$('guide').showModal()};$('export').onclick=download;
$('zoom').onclick=()=>{txt('zoom',$('detail').classList.toggle('big')?'Fit':'2×')};$('close').onclick=()=>$('light').close();
$('light').addEventListener('click',pause,true);
for(let id of ['left','right'])document.addEventListener('click',e=>{if(e.target.closest('#'+id))pause()},true);
document.addEventListener('keydown',e=>{
 if(active!=='Replay'||document.querySelector('dialog[open]')||e.ctrlKey||e.altKey||e.metaKey||e.target.matches('select,input'))return;
 if(e.code==='Space'){if(e.target.closest('button')&&e.target.id!=='play')return;e.preventDefault();toggle()}
 const steps={ArrowLeft:at-1,ArrowRight:at+1,Home:0,End:len-1};if(Object.hasOwn(steps,e.key)){e.preventDefault();jump(steps[e.key])}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
at=99;change('Replay');
