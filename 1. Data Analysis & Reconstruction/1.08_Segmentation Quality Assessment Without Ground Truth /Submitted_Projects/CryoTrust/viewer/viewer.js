'use strict';
const $ = selector => document.querySelector(selector);
const slots = [...'ABCD'];
const classes = ['Background', 'Coating', 'Lamella', 'Crack / hole', 'Vacuum'];
const palette = ['#21304a', '#ffc563', '#53bfde', '#ff5972', '#a28aea'];
const colors = palette.map(hex => hex.slice(1).match(/../g).map(x => parseInt(x,16)));
const gapText = n => n > 0 && n < .00001 ? n.toExponential(2) : n.toFixed(5);
const pct = n => (n*100).toFixed(2)+'%';
const fmt = n => n.toFixed(4);
let catalog, current, queue, visible, selected, choice, dirty = false;
let method = 'score', reviews = {}, request = 0, maps;
let scale = 1, cx, cy, cursor, drag, showHeat = false;
const canvases = {};
const storageKey = () => 'cryotrust-v1-'+catalog.run_id;
const reviewKey = id => method+'/'+id;

function button(text, click) {
  const b = document.createElement('button');
  b.textContent = text;
  b.onclick = click;
  return b;
}

function setup() {
  setupMethods();
  setupScience();
  setupDemo();
  $('#legend').innerHTML = classes.map((name,i) =>
    '<span><i style="background:'+palette[i]+'"></i>'+name+'</span>').join('');
  for (const s of slots) {
    const tile = button('', () => selectMask(s));
    tile.innerHTML = '<span class="line">Mask '+s+'<small></small></span><canvas></canvas>';
    tile.id = 'tile'+s;
    $('#tiles').append(tile);
    canvases[s] = tile.querySelector('canvas');
  }
  canvases.raw = $('#raw');
  canvases.overlay = $('#overlay');
  for (const canvas of Object.values(canvases)) bindViewport(canvas);
  for (const s of [...slots, 'Defer']) {
    const b = button(s, () => {
      choice = s;
      if (s !== 'Defer') selectMask(s);
      edit();
    });
    b.dataset.choice = s;
    $('#choices').append(b);
  }
  $('#save').onclick = save;
  $('#note').oninput = edit;
  $('#reviews').onclick = () => download('reviews', Object.values(reviews));
  $('#export').onclick = () => {
    const item = active();
    download(current.id+'-'+method, item.rows.map(row => ({
      image_id: current.id, method, run_id: catalog.run_id, batch: current.batch,
      bits: current.bits, experiment_id: catalog.experiment.experiment_id,
      direction: methodInfo(method).direction, ...row, tie_policy:catalog.experiment.tie_policy,
      gap: item.gap, mean_disagreement: item.mean
    })));
  };
  $('#find').oninput = $('#filter').onchange = () => { listCases(); reveal(); };
  $('#first').onclick = () => {
    $('#find').value = '';
    $('#filter').value = 'all';
    listCases();
    openCase(queue[0].id);
    reveal();
  };
  $('#prev').onclick = () => step(-1);
  $('#next').onclick = () => step(1);
  $('#method').onchange = e => {
    if (!canLeave()) { e.target.value = method; return; }
    method = e.target.value;
    queue = getQueue();
    listCases();
    if (current) present();
    reveal();
  };
  $('#heat').onclick = () => { showHeat = !showHeat; updateView(); };
  $('#alpha').oninput = draw;
  $('#plus').onclick = () => zoom(2);
  $('#minus').onclick = () => zoom(.5);
  $('#reset').onclick = reset;
  $('#jump').onclick = () => {
    if (current.id === 'img_0085') {
      comparing = true;
      reference = 'B';
      edges = differences = false;
      selectMask('D');
      focusPixel(764, 758, 2);
    } else {
      focusPixel(917, 612);
    }
  };
  window.onbeforeunload = e => { if (dirty) { e.preventDefault(); e.returnValue = ''; } };
}

async function fetchJSON(path) {
  const r = await fetch(path);
  if (!r.ok) {
    const data = await r.json().catch(() => ({}));
    throw new Error(data.error || 'Could not load '+path+' ('+r.status+')');
  }
  return r.json();
}

const getQueue = () => catalog.runs[method] || catalog.ids.map(id => ({id}));
const active = () => current.local ? current.local[method] : queue.find(c => c.id === current.id);
const canLeave = () => !dirty || confirm('Discard the unsaved review?');

function listCases() {
  const query = $('#find').value.trim().toLowerCase();
  const filter = $('#filter').value;
  const done = queue.filter(c => reviews[reviewKey(c.id)]).length;
  $('#progress').textContent = done+' of '+queue.length+' reviewed';
  $('#percent').textContent = Math.round(100*done/queue.length)+'%';
  $('#meter').max = queue.length;
  $('#meter').value = done;
  $('#reviews').disabled = !Object.keys(reviews).length;
  visible = queue.filter(c => {
    const review = reviews[reviewKey(c.id)];
    return c.id.toLowerCase().includes(query) &&
      (filter === 'all' || (filter === 'done' && review) ||
       (filter === 'open' && !review) || (filter === 'defer' && review?.choice === 'Defer') ||
       (filter === 'tie' && c.rows?.[0].tied_first));
  });
  $('#count').textContent = visible.length;
  const list = $('#cases');
  list.replaceChildren();
  for (const item of visible) {
    const id = item.id;
    const b = button(id, () => openCase(id));
    b.dataset.id = id;
    const review = reviews[reviewKey(id)];
    const dot = document.createElement('i');
    dot.className = !review ? '' : review.choice === 'Defer' ? 'defer' : 'done';
    b.prepend(dot);
    const value = document.createElement('span');
    if (item.rows?.[0].tied_first) {
      value.textContent = 'Tie';
      value.className = 'tie';
    } else value.textContent = item.gap == null ? '' : item.gap < .00005 ? gapText(item.gap) : fmt(item.gap);
    b.append(value);
    b.classList.toggle('active',id === current?.id);
    list.append(b);
  }
  if (!visible.length) list.innerHTML = '<p>No matching cases</p>';
  const pos = visible.findIndex(c => c.id === current?.id);
  $('#prev').disabled = pos <= 0;
  $('#next').disabled = pos >= visible.length-1;
}

function step(delta) {
  const pos = visible.findIndex(c => c.id === current?.id);
  const target = visible[pos+delta];
  if (target) openCase(target.id);
}

function reveal() {
  const b = $('#cases .active');
  if (!b) return;
  const list = $('#cases');
  if (list.scrollHeight > list.clientHeight) {
    list.scrollTop += b.getBoundingClientRect().top - list.getBoundingClientRect().top
                     - Math.floor(list.clientHeight*.3 / b.offsetHeight)*b.offsetHeight;
  } else list.scrollLeft = b.offsetLeft-20;
}

async function openCase(id) {
  if (current?.id === id || !canLeave()) return;
  const ticket = ++request;
  maskProfiles.clear();
  current = null;
  dirty = false;
  maps = null;
  $('#figure').disabled = $('#report').disabled = true;
  selected = null;
  drag = null;
  $('main').dataset.ready = '';
  $('.workspace').hidden = true;
  $('#status').hidden = false;
  $('#status').textContent = 'Loading '+id+'…';
  $('#current').textContent = id;
  $('#batch').textContent = 'Dataset 3';
  $('#spec').textContent = '';
  listCases();
  try {
    const data = await fetchJSON('/api/case/'+encodeURIComponent(id));
    if (request !== ticket) return;
    const decoded = await prepare(data);
    if (request !== ticket) return;
    maps = decoded;
    current = data;
    const {width,height} = maps.raw;
    for (const c of Object.values(canvases)) {
      c.width = width;
      c.height = height;
    }
    $('#spec').textContent = width+' × '+height+'  ·  '+data.bits+'-bit';
    $('#batch').textContent = 'Dataset 3   /   '+data.batch.replace('_',' ');
    $('#jump').hidden = !['img_0015','img_0085'].includes(id) || width !== 1536 || height !== 1024;
    $('#jump').textContent = id === 'img_0085' ? 'Compare lower boundary' : 'Inspect example';
    initScience();
    $('#status').hidden = true;
    $('.workspace').hidden = false;
    listCases();
    reset();
    present();
    $('#figure').disabled = $('#report').disabled = false;
    reveal();
    $('main').dataset.ready = id;
  } catch (e) {
    if (request !== ticket) return;
    current = null;
    $('.workspace').hidden = true;
    $('#status').hidden = false;
    $('#status').textContent = id+' · '+e.message;
  }
}

function present() {
  const item = active();
  const info = methodInfo(method);
  const source = current.local ? 'Local preview' :
    info.source==='imported' ? 'Imported '+info.version : 'Saved evidence';
  $('#mode').textContent = source+' · '+info.direction+' first · '+catalog.run_id.slice(0,7);
  caseMethods();
  $('#ranks').replaceChildren();
  for (const r of item.rows) {
    const b = button('', () => selectMask(r.label));
    b.dataset.slot = r.label;
    const amount = scoreLength(r,item);
    b.innerHTML = '<span>'+r.rank+'</span><strong>'+r.label+'</strong>'+
      (r.tied_first ? '<em>Tie</em>' : '')+'<i style="--amount:'+amount+'%"></i>'+
      scoreText(r);
    $('#ranks').append(b);
    $('#tile'+r.label+' small').textContent = r.tied_first ? 'Tie' : '#'+r.rank;
  }
  $('#gap').textContent = gapText(item.gap);
  $('#mean').textContent = proportion(item.mean);
  $('#warning').hidden = !item.missing && !item.rows[0].tied_first;
  $('#warning').textContent = item.missing ? 'No lamella in any mask. Review manually.' :
    item.gap > 0 ? 'Tied lead within '+item.rows[0].tie_atol+'. The gap shows the raw difference.' :
    'Tied lead. Compare all highlighted leaders.';
  $('#explain').textContent = (info.description || info.name)+
    (info.source==='imported' ? ' Bars show relative standing within this case. Values use the original scale.' : '');
  const saved = reviews[reviewKey(current.id)];
  choice = saved?.choice || null;
  restorePoint(saved);
  $('#note').value = saved?.note || '';
  dirty = false;
  updateDecision();
  selectMask(selected || (slots.includes(choice) ? choice : item.rows[0].label));
}

function selectMask(s) {
  if (s === reference) reference = selected || slots.find(x => x !== s);
  selected = s;
  const row = active().rows.find(r => r.label === s);
  for (const x of slots) {
    $('#tile'+x).setAttribute('aria-pressed',x === s);
    $('[data-slot="'+x+'"]').setAttribute('aria-pressed',x === s);
  }
  $('#overlayLabel').textContent = 'Mask '+s+' · overlay';
  $('#evidence').textContent = 'Mask '+s+' · Peer Dice '+fmt(row.peer)+
    ' · Contrast '+fmt(row.contrast)+' · Lamella '+row.lamella_px+' px · Defect '+row.defect_px+' px';
  updateView();
}

function updateDecision() {
  for (const b of $('#choices').children) b.setAttribute('aria-pressed',b.dataset.choice === choice);
  $('#save').disabled = !choice || !dirty;
  $('#saved').textContent = dirty ? 'Unsaved' : choice ? 'Saved' : '';
  $('#feedback').textContent = dirty ? (choice ? 'Save before changing cases' : 'Choose a mask or defer to save') :
    choice ? 'Saved in this browser only' : 'Reviews stay in this browser';
}
function edit() { dirty = true; updateDecision(); }
function save() {
  const id = current.id;
  const updated = {...reviews, [reviewKey(id)]: {
    image_id:id, method, run_id:catalog.run_id, experiment_id:catalog.experiment.experiment_id, choice, note:$('#note').value,
    timestamp:new Date().toISOString(), ...reviewPoint()
  }};
  try {
    localStorage.setItem(storageKey(),JSON.stringify(updated));
  } catch {
    $('#feedback').textContent = 'Storage unavailable. Review was not saved.';
    return;
  }
  reviews = updated;
  dirty = false;
  updateDecision();
  listCases();
  reveal();
}

function download(name, rows) {
  if (!rows.length) return;
  const fields = [...new Set(rows.flatMap(row => Object.keys(row)))];
  const cell = v => {
    const prefix = typeof v === 'string' && /^\s*[=@+\-]/.test(v) ? "'" : '';
    return '"'+prefix+String(v ?? '').replaceAll('"','""')+'"';
  };
  const csv = [fields,...rows.map(r=>fields.map(k=>r[k]))]
    .map(row=>row.map(cell).join(',')).join('\r\n');
  saveFile(name+'.csv', csv, 'text/csv');
}

function saveFile(name, content, mime) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([content],{type:mime+';charset=utf-8'}));
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(()=>URL.revokeObjectURL(link.href),1500);
}

async function decode(source) {
  const image = new Image();
  image.src = 'data:image/png;base64,'+source;
  await image.decode();
  const c = document.createElement('canvas');
  c.width = image.naturalWidth;
  c.height = image.naturalHeight;
  c.getContext('2d').drawImage(image,0,0);
  return c;
}

async function prepare(data) {
  const [raw, votes, ...masks] = await Promise.all(
    [data.image,data.votes,...slots.map(s=>data.masks[s])].map(decode));
  const layers = {raw,votes,labels:{}};
  function recolor(c,heat) {
    const ctx = c.getContext('2d');
    const im = ctx.getImageData(0,0,c.width,c.height);
    const values = new Uint8Array(c.width*c.height);
    const pixels = im.data;
    for (let i=0,j=0; i<values.length; i++,j+=4) {
      const v = values[i] = pixels[j];
      const rgb = heat ? splitColors[v] : colors[v];
      pixels[j] = rgb[0]; pixels[j+1] = rgb[1]; pixels[j+2] = rgb[2];
      pixels[j+3] = heat ? (v === 0 ? 0 : 218) : 255;
    }
    ctx.putImageData(im,0,0);
    return values;
  }
  layers.disagreement = recolor(votes,true);
  slots.forEach((s,i) => {
    layers[s] = masks[i];
    layers.labels[s] = recolor(masks[i],false);
  });
  return layers;
}

function reset() {
  scale = 1;
  cx = maps.raw.width/2;
  cy = maps.raw.height/2;
  cursor = null;
  locked = false;
  draw();
}
function zoom(factor, point) {
  const next = Math.min(32,Math.max(1,scale*factor));
  if (point) {
    cx += (point[0]-cx)*(1-scale/next);
    cy += (point[1]-cy)*(1-scale/next);
  }
  scale = next;
  draw();
}

function draw() {
  if (!maps || !selected) return;
  const w = maps.raw.width, h = maps.raw.height;
  const dx = w/scale/2, dy = h/scale/2;
  cx = Math.max(dx,Math.min(w-dx,cx));
  cy = Math.max(dy,Math.min(h-dy,cy));
  const alpha = Number($('#alpha').value);
  $('#opacity').textContent = alpha+'%';
  $('#reset').textContent = scale+'×';
  $('#minus').disabled = scale === 1;
  $('#plus').disabled = scale === 32;
  for (const [key,c] of Object.entries(canvases)) {
    const ctx = c.getContext('2d');
    const layer = (src,opacity=1) => {
      ctx.globalAlpha = opacity;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(src,cx-dx,cy-dy,2*dx,2*dy,0,0,w,h);
    };
    layer(key === 'overlay' ? maps.raw : maps[key]);
    if (key === 'overlay') layer(rightLayer, alpha/100);
    if (key === 'raw' && comparing) layer(leftLayer, alpha/100);
    if (key === 'raw' && !comparing && showHeat) layer(maps.votes);
    ctx.globalAlpha = 1;
    if (cursor) {
      const x = (cursor[0]+.5-cx)*scale+w/2;
      const y = (cursor[1]+.5-cy)*scale+h/2;
      const unit = w/Math.max(1,c.clientWidth);
      ctx.beginPath();
      ctx.arc(x,y,6*unit,0,2*Math.PI);
      ctx.strokeStyle = '#111827';
      ctx.lineWidth = unit*3;
      ctx.stroke();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = unit*1.4;
      ctx.stroke();
    }
  }
  const probe = $('#probe');
  $('#offsetInfo').hidden = !locked || !cursor ||
    (Math.abs(cursor[0]+.5-cx) <= dx && Math.abs(cursor[1]+.5-cy) <= dy);
  probe.classList.toggle('locked',locked);
  $('#attach').disabled = !cursor;
  if (!cursor) {
    probe.textContent = 'Move over an image to compare labels at the same pixel.';
    return;
  }
  const [x,y] = cursor;
  const i = y*w+x;
  probe.innerHTML = '<span>Row '+y+' · Col '+x+'</span>'+
    slots.map(s=>'<span>'+s+' '+classes[maps.labels[s][i]]+'</span>').join('')+
    '<b>'+(maps.disagreement[i]*25)+'% disagreement</b>';
}

function bindViewport(canvas) {
  function point(e) {
    const b = canvas.getBoundingClientRect();
    return [cx+((e.clientX-b.left)/b.width-.5)*canvas.width/scale,
            cy+((e.clientY-b.top)/b.height-.5)*canvas.height/scale];
  }
  canvas.onwheel = e => {
    if (e.ctrlKey) return;
    e.preventDefault();
    zoom(e.deltaY<0 ? 2 : .5,point(e));
  };
  canvas.ondblclick = reset;
  canvas.onpointerdown = e => {
    if (e.button !== 0) return;
    drag = {x:e.clientX,y:e.clientY,cx,cy,moved:false};
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointerup = e => {
    if (!maps || !drag || drag.moved || !canvas.id) return;
    const [x,y] = point(e);
    locked = !locked;
    cursor = [Math.min(canvas.width-1,Math.max(0,Math.floor(x))),
              Math.min(canvas.height-1,Math.max(0,Math.floor(y)))];
    if (locked) {
      maskProfiles.setColumn(cursor[0]);
      $('#goRow').value = cursor[1];
      $('#goCol').value = cursor[0];
    }
    draw();
  };
  canvas.onlostpointercapture = () => { drag = null; };
  canvas.onpointermove = e => {
    if (!maps) return;
    if (drag) {
      if (Math.hypot(e.clientX-drag.x, e.clientY-drag.y) < 3 && !drag.moved) return;
      drag.moved = true;
      cx = drag.cx-(e.clientX-drag.x)*canvas.width/canvas.clientWidth/scale;
      cy = drag.cy-(e.clientY-drag.y)*canvas.height/canvas.clientHeight/scale;
    }
    const [x,y] = point(e);
    if (!locked) cursor = [Math.max(0,Math.min(canvas.width-1,Math.floor(x))),
              Math.max(0,Math.min(canvas.height-1,Math.floor(y)))];
    if (!canvas.frame) canvas.frame = requestAnimationFrame(()=>{
      canvas.frame = null;
      draw();
    });
  };
}

async function start() {
  catalog = await fetchJSON('/api/index');
  setup();
  try { reviews = JSON.parse(localStorage.getItem(storageKey()) || '{}'); }
  catch { reviews = {}; }
  if (!catalog.runs.score) {
    $('#queueTitle').textContent = 'Image browser';
    $('#sort').textContent = 'ID order';
    $('#filter option[value=tie]').disabled = true;
  }
  queue = getQueue();
  await openCase(catalog.ids.includes('img_0015') ? 'img_0015' : catalog.ids[0]);
}

start().catch(e => { $('#status').textContent = e.message; });
