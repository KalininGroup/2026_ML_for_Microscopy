'use strict';

const el = id => document.getElementById(id);
const slots = [...'ABCD'];
const choices = [...slots, 'Defer'];
const classes = ['Background','Coating','Lamella','Crack / hole','Vacuum'];
const colors = ['#21304a','#ffc563','#53bfde','#ff5972','#a28aea'];
const identity = /^[A-Za-z0-9_-]{1,32}$/;
const canvas = el('image');
const ctx = canvas.getContext('2d');
const now = () => new Date().toISOString();
const show = (id,visible) => { el(id).hidden = !visible; };
const text = (id,value) => { el(id).textContent = value; };
let meta, reviewer, pair, ids, current, record, raw, overlays, points, loading = false;
let decisions = new Map();
let maskIDs, profilePoint, rawBits;
// Judgments are entered on the SEM before masks are available. No score depends on them.
const contextOptions = {
  framing: {unknown:'Unassessed', full:'Fully visible', partial:'Partial view'},
  damage: {unknown:'Unassessed', none:'None apparent', possible:'Possible damage'},
  coating: {unknown:'Unassessed', visible:'Visible', unclear:'Unclear or obscured'}
};
for (const [field,options] of Object.entries(contextOptions)) {
  for (const [value,label] of Object.entries(options)) el(field).add(new Option(label,value));
}
function rawContext() {
  return Object.fromEntries(Object.keys(contextOptions).map(k=>[k,el(k).value]));
}
function validContext(value) {
  return value && typeof value==='object' && !Array.isArray(value) &&
    Object.keys(value).length===Object.keys(contextOptions).length &&
    Object.entries(contextOptions).every(([key,options])=>
      typeof value[key]==='string' && Object.hasOwn(options,value[key]));
}
function showCriteria(context) {
  const tips=['Compare mask boundaries with intensity changes on the SEM.'];
  if (context.framing==='partial') tips.push('Judge visible edges only. A cropped edge can interrupt the outline. Skip symmetry and centering.');
  else if (context.framing==='full' && context.damage==='none')
    tips.push('Check continuity. Use symmetry, rectangularity and centering as supporting cues only.');
  else tips.push('Avoid assuming a complete or symmetric outline. Check continuity where visible.');
  if (context.damage==='possible')
    tips.push('Check whether a possible crack lies inside the lamella or along an exposed edge. Damage can interrupt continuity.');
  tips.push(context.coating==='visible' ?
    'Trace the visible GIS band. Compare gaps and variation along its length.' :
    'Check GIS continuity only where the coating is visible. An obscured band is inconclusive.');
  el('criteria').querySelector('ul').replaceChildren(...tips.map(t=>{
    const li=document.createElement('li');
    li.textContent=t;
    return li;
  }));
}

function inspectLocation(slot,x,y,region=null,scroll=true) {
  profilePoint=[x,y];
  const view=el('viewport');
  let zoom=4, centerX=x+.5, centerY=y+.5;
  if (region) {
    const {x0,x1,y0,y1}=region;
    centerX=(x0+x1+1)/2;
    centerY=(y0+y1+1)/2;
    const fit=Math.min(raw.width/(x1-x0+13),
      raw.width*parseFloat(getComputedStyle(view).maxHeight)/view.clientWidth/(y1-y0+13));
    zoom=[8,4,2,1].find(z=>z<=fit) || 1;
  }
  el('zoom').value=String(zoom);
  canvas.style.width=zoom*100+'%';
  paint(slot);
  view.scrollTo(centerX*canvas.clientWidth/raw.width-view.clientWidth/2,
                centerY*canvas.clientHeight/raw.height-view.clientHeight/2);
  if (scroll) view.scrollIntoView({block:'center'});
}
function showPointChecks() {
  const box=el('pointChecks');
  box.replaceChildren();
  show('pointChecks',!!points.length);
  if (!points.length) return;
  const heading=document.createElement('strong');
  heading.textContent='Marked points · compare labels';
  box.append(heading);
  for (const [x,y] of points) {
    const b=document.createElement('button');
    const labels=slots.map(s=>s+' '+classes[maskIDs[s][y*raw.width+x]]);
    b.textContent='('+y+', '+x+')  ·  '+labels.join('   ·   ');
    b.onclick=()=>{
      maskProfiles.setColumn(x);
      inspectLocation(selected,x,y);
    };
    box.append(b);
  }
}


async function request(path) {
  if (window.offlineReview) {
    if (!Object.hasOwn(window.offlineReview, path)) throw Error('Unavailable in this review.');
    return window.offlineReview[path];
  }
  const response = await fetch('/api/'+path);
  if (!response.ok) throw Error('Could not read '+path+'. Check the Dataset 3 files and reload.');
  return response.json();
}

function action(id, event, task) {
  el(id).addEventListener(event, async e => {
    e.preventDefault();
    if (loading) return;
    loading = true;
    show('error',false);
    const controls = ['session','imports','enter'].map(el);
    controls.forEach(node => { node.inert = true; });
    try { await task(); }
    catch (err) {
      text('error',err.message);
      if (el('session').hidden && el('welcome').hidden && !pair) show('welcome',true);
      show('error',true);
      el('error').scrollIntoView({block:'nearest'});
    } finally {
      controls.forEach(node => { node.inert = false; });
      loading = false;
    }
  });
}

function requireID(value) {
  if (!identity.test(value)) throw Error('Use 1–32 letters, digits, hyphens or underscores for the ID.');
  return value.toLowerCase();
}

function download(name, data) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)], {type:'application/json'}));
  a.download = name+'.json';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}

// A dedicated, case-specific record prevents a second tab from replacing the whole session.
function key(id) {
  return JSON.stringify(['independent-v1',meta.protocol,meta.experiment,meta.inputs,reviewer,id]);
}
function read(id) {
  return JSON.parse(localStorage.getItem(key(id)));
}
function save(next) {
  try {
    if (JSON.stringify(read(current)) !== JSON.stringify(record)) {
      throw Error('Changed');
    }
    localStorage.setItem(key(current),JSON.stringify(next));
  } catch (error) {
    throw Error(error.message==='Changed' ? 'This record changed in another tab. Reload before continuing.' :
      'Unable to save in this browser. The next stage stays hidden.');
  }
  record = next;
}

function exportReviews() {
  const reviews = ids.map(read).filter(r=>r?.choice);
  if (!reviews.length) throw Error('Finish a mask decision before exporting.');
  download('independent-'+reviewer+'-'+meta.experiment,
    {schema:1,protocol:meta.protocol,experiment:meta.experiment,run:meta.run,inputs:meta.inputs,reviewer,reviews});
}

async function decode(png) {
  const img = new Image();
  img.src = 'data:image/png;base64,'+png;
  await img.decode();
  return img;
}

async function makeOverlay(png,slot) {
  const img = await decode(png);
  if (img.width!==raw.width || img.height!==raw.height) throw Error('Inconsistent image dimensions.');
  const layer = document.createElement('canvas');
  layer.width=img.width;
  layer.height=img.height;
  const c=layer.getContext('2d');
  c.drawImage(img,0,0);
  const pixels=c.getImageData(0,0,img.width,img.height);
  const ids=maskIDs[slot]=new Uint8Array(img.width*img.height);
  const rgb=colors.map(hex=>[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)));
  for(let i=0;i<pixels.data.length;i+=4) {
    ids[i/4]=pixels.data[i];
    const color=rgb[ids[i/4]];
    if (!color) throw Error('Invalid mask class.');
    pixels.data.set(color,i);
  }
  c.putImageData(pixels,0,0);
  return layer;
}

let selected = '';
function paint(slot=selected) {
  selected=slot;
  ctx.drawImage(raw,0,0);
  if (slot) {
    ctx.globalAlpha=Number(el('opacity').value)/100;
    ctx.drawImage(overlays[slot],0,0);
    ctx.globalAlpha=1;
  }
  text('layer',slot?'Mask '+slot+' over SEM':'SEM image');
  for(const s of ['',...slots]) el(s?'mask'+s:'raw').setAttribute('aria-pressed',String(s===slot));
  const scale=canvas.width / (canvas.clientWidth || canvas.width);
  function marker([x,y],color) {
    ctx.beginPath();
    ctx.arc(x+.5,y+.5,(color==='#70cfff'?10:6)*scale,0,Math.PI*2);
    ctx.strokeStyle='#13253f';
    ctx.lineWidth=4*scale;
    ctx.stroke();
    ctx.strokeStyle=color;
    ctx.lineWidth=2*scale;
    ctx.stroke();
  }
  if (pair) pair.shared.get(current).forEach((r,i)=>r.points.forEach(pt=>marker(pt,i?'#ffb64d':'#70cfff')));
  else points.forEach(pt=>marker(pt,'#ffb64d'));
  if (profilePoint) marker(profilePoint,'#ffffff');
  text('points',points.map(([x,y])=>'('+y+', '+x+')').join('  '));
  el('undo').disabled=!points.length;
}
function mark(x,y) {
  if (record || pair || !raw) return;
  if (points.length>=12) throw Error('Undo a point to replace it.');
  if (![x,y].every(Number.isInteger) || x<0 || x>=raw.width || y<0 || y>=raw.height)
    throw Error('Enter a row and column inside the image.');
  if (!points.some(([a,b])=>x===a && y===b)) points.push([x,y]);
  paint();
}

function refresh() {
  if (pair) {
    for (const option of el('case').options) {
      const state=decisions.has(option.value)?'Resolved':status(...pair.shared.get(option.value));
      option.textContent=option.value+' · '+state;
    }
    text('progress',decisions.size+' / '+pair.unresolved+' resolutions recorded');
    return;
  }
  let done=0;
  for (const option of el('case').options) {
    const saved=read(option.value);
    option.textContent=option.value+(saved?.choice?' · saved':saved?' · observed':'');
    if(saved?.choice) done++;
  }
  text('progress',reviewer+'  ·  '+done+' / '+ids.length+' completed');
  el('export').disabled=!done;
}

function description(r) {
  const coords=r.points.map(([x,y])=>'('+y+', '+x+')').join(' ');
  const context=r.context ?
    'View · '+contextOptions.framing[r.context.framing]+'\nDamage · '+contextOptions.damage[r.context.damage]+
    '\nGIS · '+contextOptions.coating[r.context.coating]+'\n' : '';
  return context+r.confidence+' confidence · '+(coords || 'No points marked')+'\n'+r.cue;
}

function stage() {
  show('observation',!pair && !record);
  show('record',!!record);
  show('candidates',!!record && !record.choice);
  show('sealed',!!record?.choice);
  show('resolution',!!pair);
  show('results',false);
  showDepthWarning(null);
  show('reveal',!window.offlineReview);
  show('masks',!!overlays);
  show('criteria',!!record?.context && !!overlays);
  if (record?.context && overlays) showCriteria(record.context);
  canvas.style.cursor=overlays?'default':'crosshair';
  text('hint',overlays?'Use SEM for the original view. Coordinates are (row, column).':
    'Zoom for detail. Scroll to pan. Markers use original image coordinates.');
  if (record) text('record',description(record));
  if (record?.choice) {
    text('decision',record.choice==='Defer'?'Deferred':'Selected mask '+record.choice);
    text('explanation',record.note);
  }
  if (pair) {
    text('hint','Blue rings mark the first reviewer’s points. Amber rings mark the second reviewer’s points.');
    renderComparison();
  }
  refresh();
}

async function loadMasks(id) {
  const {masks,vacuum}=await request('overlays/'+id);
  const layers={};
  maskIDs={};
  for(const s of slots) layers[s]=await makeOverlay(masks[s],s);
  overlays=layers;
  maskProfiles.load(maskIDs,raw,inspectLocation,vacuum);
  showPointChecks();
}

async function openCase(id) {
  show('session',false);
  maskProfiles.clear();
  profilePoint=null;
  maskIDs=null;
  el('pointChecks').replaceChildren();
  el('results').tBodies[0].replaceChildren();
  current=id;
  el('case').value=id;
  record=pair?null:read(id);
  const result=await request('raw/'+id);
  rawBits=result.bits;
  raw=await decode(result.image);
  canvas.width=raw.width;
  canvas.height=raw.height;
  el('zoom').value='1';
  canvas.style.width='100%';
  text('spec',raw.width+' × '+raw.height+' · '+result.bits+'-bit');
  for(const name of ['x','y','cue','confidence','choice','note','reason','ruling']) el(name).value='';
  for(const field of Object.keys(contextOptions)) el(field).value='unknown';
  points=record?.points || [];
  overlays=null;
  if(record || pair) {
    const rows=pair?pair.shared.get(id):[record];
    if(rows.some(r=>r.width!==raw.width || r.height!==raw.height))
      throw Error('Review dimensions differ from the SEM image.');
    await loadMasks(id);
  }
  stage();
  show('session',true);
  el('viewport').scrollTo(0,0);
  paint('');
}

async function start() {
  el('case').replaceChildren(...ids.map(id=>new Option(id,id)));
  el('next').disabled=ids.length<2;
  show('export',!pair);
  show('exportPair',!!pair);
  await openCase(pair?ids[0]:ids.find(i=>!read(i)?.choice) || ids[0]);
  show('welcome',false);
  show('compareMode',!pair);
}

async function lockObservation() {
  const cue=el('cue').value.trim(), confidence=el('confidence').value;
  if (!cue || !confidence) throw Error('Enter your observation and confidence first.');
  save({id:current,width:raw.width,height:raw.height,points,cue,confidence,context:rawContext(),observed:now()});
  show('observation',false);
  text('hint','Observation saved. Loading masks…');
  text('record',description(record));
  show('record',true);
  await loadMasks(current);
  stage();
  paint('');
}
function lockDecision() {
  const choice=el('choice').value;
  if (!choices.includes(choice)) throw Error('Choose a mask or defer.');
  save({...record,choice,note:el('note').value.trim(),decided:now()});
  stage();
}
async function reveal() {
  if (!record?.choice) return;
  const results=await request('results/'+current);
  const body=el('results').tBodies[0];
  body.replaceChildren();
  for(const row of results) {
    const tr=body.insertRow();
    for(const value of [row.name,row.leaders.join(' / '),Number(row.gap.toPrecision(4))])
      tr.insertCell().textContent=value;
  }
  show('results',true);
  showDepthWarning(rawBits);
  show('reveal',false);
}

// Review files are local to this browser. Only explicit, completed choices enter agreement.
async function importReviews(field) {
  const file=el(field).files[0];
  if (!file || file.size>5_000_000) throw Error('Select two review JSON files under 5 MB each.');
  const doc=JSON.parse(await file.text());
  if (doc?.protocol!==meta.protocol) {
    throw Error('Review protocol mismatch. Use two exports from this kit. Open older reviews in their original kit.');
  }
  if (doc.schema!==1 || doc.experiment!==meta.experiment || doc.run!==meta.run ||
      doc.inputs!==meta.inputs || !Array.isArray(doc.reviews) || !doc.reviews.length ||
      typeof doc.reviewer!=='string' || requireID(doc.reviewer)!==doc.reviewer) {
    throw Error('Expected completed independent reviews from this experiment.');
  }
  const ids=new Set(meta.ids);
  const short=s=>typeof s==='string' && s.length<=1000;
  for (const r of doc.reviews) {
    if (!validContext(r?.context) ||
        !ids.delete(r.id) || !choices.includes(r.choice) || !short(r.cue) || !r.cue.trim() ||
        !short(r.note) || !['Low','Medium','High'].includes(r.confidence) ||
        !short(r.observed) || !short(r.decided) || !(Date.parse(r.observed)<=Date.parse(r.decided)) ||
        ![r.width,r.height].every(n=>Number.isSafeInteger(n) && n>0) ||
        !Array.isArray(r.points) || r.points.length>12 ||
        !r.points.every(p=>Array.isArray(p) && p.length===2 && p.every(Number.isInteger) &&
          p[0]>=0 && p[0]<r.width && p[1]>=0 && p[1]<r.height)) {
      throw Error('Invalid, duplicate or unknown case in '+doc.reviewer+' export.');
    }
  }
  return doc;
}

function status(a,b) {
  if ([a.choice,b.choice].includes('Defer')) return 'Deferred';
  return a.choice===b.choice?'Agreement':'Conflict';
}

function resetPair() {
  show('session',false);
  show('agreement',false);
  pair=null;
  decisions=new Map();
}
async function compare() {
  resetPair();
  const [a,b]=await Promise.all(['first','second'].map(importReviews));
  if (a.reviewer===b.reviewer) throw Error('Use two different reviewer IDs.');
  const other=new Map(b.reviews.map(row=>[row.id,row]));
  const shared=new Map();
  const counts={Conflict:0,Deferred:0,Agreement:0};
  for (const r of a.reviews) {
    const second=other.get(r.id);
    if (!second) continue;
    if (r.width!==second.width || r.height!==second.height) throw Error('Mismatched image sizes.');
    shared.set(r.id,[r,second]);
    counts[status(r,second)]++;
  }
  if (!shared.size) throw Error('The exports have no images in common.');
  const eligible=counts.Agreement+counts.Conflict;
  const agreement=eligible?counts.Agreement+' / '+eligible+' ('+(100*counts.Agreement/eligible).toFixed(1)+'%)':'Unavailable';
  const unmatched=a.reviews.length+b.reviews.length-2*shared.size;
  text('agreement','Mask agreement  '+agreement+'  ·  '+counts.Conflict+' conflicts  ·  '+
    counts.Deferred+' deferred  ·  '+unmatched+' unpaired');
  show('agreement',true);
  const payload = new TextEncoder().encode(JSON.stringify([a,b].sort((x,y)=>x.reviewer.localeCompare(y.reviewer))));
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256',payload));
  const storage = 'adjudication-v1-'+Array.from(hash,n=>n.toString(16).padStart(2,'0')).join('');
  decisions = new Map(JSON.parse(localStorage.getItem(storage) || '[]'));
  pair={reviewers:[a,b],shared,counts,unmatched,storage,unresolved:shared.size-counts.Agreement};
  ids=[...shared.keys()].sort((x,y)=>Number(status(...shared.get(x))==='Agreement')-
    Number(status(...shared.get(y))==='Agreement') || x.localeCompare(y));
  await start();
}

function renderComparison() {
  const rows=pair.shared.get(current), state=status(...rows);
  text('outcome',state);
  const cards=el('reviewCards');
  cards.replaceChildren();
  rows.forEach((r,i)=>{
    const card=document.createElement('div');
    card.className='review';
    card.textContent=pair.reviewers[i].reviewer+' · '+r.choice+'\n'+description(r)+(r.note?'\n'+r.note:'');
    cards.append(card);
  });
  const decision=decisions.get(current);
  show('adjudicate',!decision && state!=='Agreement');
  text('resolved',decision?decision.expert+' · '+decision.choice+' · '+decision.reason:'');
}
function resolve() {
  const expert=requireID(el('expert').value.trim());
  if (pair.reviewers.some(r=>r.reviewer===expert)) throw Error('Use a third ID for the adjudicator.');
  const choice=el('ruling').value, reason=el('reason').value.trim();
  if (!choice || !reason) throw Error('Choose a resolution and enter the reason.');
  const updated=new Map(JSON.parse(localStorage.getItem(pair.storage) || '[]'));
  if (updated.has(current)) throw Error('An adjudication already exists. Reopen the comparison.');
  updated.set(current,{id:current,expert,choice,reason,time:now()});
  localStorage.setItem(pair.storage,JSON.stringify([...updated]));
  decisions=updated;
  renderComparison();
  refresh();
}

function hasDraft() {
  if (pair) return !el('session').hidden && !el('adjudicate').hidden && (el('reason').value || el('ruling').value);
  return !el('session').hidden && !record?.choice &&
    (record ? el('choice').value || el('note').value :
      points.length || el('cue').value || el('confidence').value ||
      Object.values(rawContext()).some(v=>v!=='unknown'));
}
function move(target) {
  if (hasDraft() && !confirm('Discard the unsaved inputs for this case?')) {
    el('case').value=current;
    return;
  }
  return openCase(target);
}

for (const name of ['choice','ruling']) {
  el(name).add(new Option('Select a decision',''));
  choices.forEach(c=>el(name).add(new Option(c==='Defer'?c:'Mask '+c,c)));
}
classes.forEach((name,i)=>{
  const item=document.createElement('span'), chip=document.createElement('i');
  chip.style.background=colors[i];
  item.append(chip,' '+name);
  el('legend').append(item);
});
action('enter','submit',()=>{
  reviewer=requireID(el('reviewer').value.trim());
  ids=meta.ids;
  return start();
});
action('case','change',()=>move(el('case').value));
action('next','click',()=>move(ids[(ids.indexOf(current)+1)%ids.length]));
action('lockObservation','click',lockObservation);
action('lockDecision','click',lockDecision);
action('export','click',exportReviews);
action('reveal','click',reveal);
action('mark','click',()=>mark(el('x').valueAsNumber,el('y').valueAsNumber));
action('undo','click',()=>{ points.pop(); paint(); });
canvas.onclick=e=>{
  if (loading) return;
  const rect=canvas.getBoundingClientRect();
  try {
    show('error',false);
    mark(Math.floor((e.clientX-rect.left)*canvas.width/rect.width),
         Math.floor((e.clientY-rect.top)*canvas.height/rect.height));
  } catch(err) { text('error',err.message); show('error',true); }
};
el('zoom').onchange=()=>{
  canvas.style.width=100*Number(el('zoom').value)+'%';
  paint();
};
el('raw').onclick=()=>{profilePoint=null; paint('');};
slots.forEach(s=>{ el('mask'+s).onclick=()=>paint(s); });
el('opacity').oninput=()=>paint();
action('compareMode','click',()=>{
  if (hasDraft() && !confirm('Discard unsaved inputs and compare completed files?')) return;
  show('welcome',false);
  show('session',false);
  show('compareMode',false);
  show('imports',true);
  text('title','Reviewer agreement');
});
for(const id of ['first','second']) el(id).onchange=resetPair;
action('compare','click',compare);
action('resolve','click',resolve);
action('exportPair','click',()=>{
  const {reviewers,counts,unmatched}=pair;
  download('comparison-'+meta.experiment,{schema:1,protocol:meta.protocol,experiment:meta.experiment,reviewers,counts,
    unmatched,decisions:[...decisions.values()]});
});
el('compareMode').disabled=true;
request('independent').then(info=>{
  if (!Number.isSafeInteger(info.protocol) || info.protocol < 1)
    throw Error('Missing review protocol. Reopen the matching viewer and data together.');
  meta=info;
  text('run','Dataset 3 · '+meta.ids.length+' images · Protocol '+meta.protocol+' · Run '+meta.run);
  el('begin').disabled=el('compareMode').disabled=false;
}).catch(err=>{ text('error',err.message); show('error',true); });
