// UI smoke test for dashboard/TEMPO-Dashboard.html (needs: npm i playwright && npx playwright install chromium).
// usage: node tests/dashboard_smoke.js dashboard/TEMPO-Dashboard.html [screenshot_dir]
// Clicks every control, steps the repair replay, toggles presentation mode, triggers each CSV export and checks for
// console errors, network requests and horizontal overflow. It asserts nothing about microscope performance.
const {chromium}=require('playwright');const path=require('path');
(async()=>{const file=path.resolve(process.argv[2]||'dashboard/TEMPO-Dashboard.html'),shots=process.argv[3];
 const b=await chromium.launch();let fail=0;const say=(ok,msg)=>{console.log((ok?'PASS ':'FAIL ')+msg);if(!ok)fail++};
 for(const vp of [{width:1440,height:900},{width:390,height:844}]){
  const ctx=await b.newContext({viewport:vp,acceptDownloads:true});const p=await ctx.newPage();const errs=[],reqs=[];
  p.on('console',m=>{if(m.type()==='error')errs.push(m.text())});p.on('pageerror',e=>errs.push(String(e)));
  p.on('request',r=>{if(!/^(file|data|blob):/.test(r.url()))reqs.push(r.url())});
  await p.goto('file://'+file);const tag=vp.width+'px';
  say(/TEMPO/.test(await p.title()),tag+' title');
  const over=()=>p.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth);
  say(await over()<=1,tag+' no horizontal overflow ('+await over()+')');
  for(const t of await p.$$('#taskTabs button')){await t.click();say((await p.textContent('#skTitle')).length>3&&await p.$('#skPlot svg')!==null,tag+' task tab '+await t.textContent())}
  let n=0;for(let i=0;i<8;i++){if(await p.isDisabled('#rpNext'))break;await p.click('#rpNext');n++}
  say(n===6&&await p.evaluate(()=>window.__rpStep)===6&&/promoted/.test(await p.textContent('#rpStage')),tag+' repair replay steps to decision ('+n+')');
  await p.click('#rpBack');say(await p.evaluate(()=>window.__rpStep)===5,tag+' replay back');
  await p.click('#rpReset');await p.evaluate(()=>{window.__rpFast=true});await p.click('#rpPlay');await p.waitForFunction(()=>window.__rpStep===6,null,{timeout:5000});say(true,tag+' replay play reaches the end');
  for(const [k,want] of [['iso',60],['prior',12],['all',72]]){await p.click(`#ptSeg button[data-k="${k}"]`);say(await p.evaluate(()=>window.__ptRows)===want&&(await p.$$('#ptPlot circle[tabindex]')).length===want,tag+' particle filter '+k+' = '+want)}
  await (await p.$('#ptPlot circle[tabindex]')).click({force:true});say(/reference particles/.test(await p.textContent('#ptSel')),tag+' point click shows numbers');
  for(const s of await p.$$('#hsSeg button')){await s.click();say(await p.evaluate(()=>window.__hsRows)>0,tag+' history filter '+await s.textContent())}
  for(const id of ['csvPairs','csvProv','csvUsage','csvCompat','csvCand']){const [d]=await Promise.all([p.waitForEvent('download'),p.click('#'+id)]);const c=await p.evaluate(()=>window.__lastCsv);
   say(c.text.split('\n').length>3&&/^tempo_.*\.csv$/.test(d.suggestedFilename()),tag+' download '+d.suggestedFilename()+' ('+(c.text.split('\n').length-1)+' rows)')}
  say(await over()<=1,tag+' still no overflow after interaction');
  if(shots){for(const id of ['overview','skills','profiles','repair','particles','history','resources','limits']){await p.evaluate(i=>{document.documentElement.style.scrollBehavior='auto';const e=document.getElementById(i);window.scrollTo(0,e.offsetTop-50)},id);await p.waitForTimeout(150);await p.screenshot({path:`${shots}/dash_${vp.width}_${id}.jpg`,type:'jpeg',quality:60})}}
  if(vp.width>800){await p.evaluate(()=>scrollTo(0,0));await p.click('#btnPresent');say(await p.evaluate(()=>document.body.classList.contains('present')&&document.querySelectorAll('main section.cur').length===1),tag+' presentation mode on');
   const total=await p.evaluate(()=>document.querySelectorAll('main section').length);for(let i=0;i<total;i++)await p.keyboard.press('ArrowRight');say(await p.evaluate(()=>window.__slide)===total-1,tag+' arrow keys reach last slide');
   await p.keyboard.press('ArrowLeft');say(await p.evaluate(()=>window.__slide)===total-2,tag+' arrow left');
   for(let i=0;i<5;i++)await p.keyboard.press('ArrowLeft');if(shots)await p.screenshot({path:`${shots}/dash_present_repair.jpg`,type:'jpeg',quality:60});
   await p.keyboard.press('Escape');say(await p.evaluate(()=>!document.body.classList.contains('present')),tag+' Escape leaves presentation mode')}
  const html=await p.content();say(!/[A-Za-z0-9._-]+@[A-Za-z0-9-]+\.[a-z]{2,}/.test(html.replace(/data:image[^"]+/g,'')),tag+' no e-mail address in page');
  say(errs.length===0,tag+' console errors: '+errs.length+(errs.length?' '+errs[0]:''));say(reqs.length===0,tag+' network requests: '+reqs.length);await ctx.close()}
 await b.close();console.log(fail?`FAILED (${fail})`:'ALL PASS');process.exit(fail?1:0)})().catch(e=>{console.error(e);process.exit(1)});
