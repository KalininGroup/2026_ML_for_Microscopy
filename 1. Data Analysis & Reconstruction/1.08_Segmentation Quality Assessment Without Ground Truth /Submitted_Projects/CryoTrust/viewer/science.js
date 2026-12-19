'use strict';

// Display-only tools. All measurements stay in source-image pixel coordinates.
const splitColors = [[0,0,0], [255,151,36], [230,57,95], [121,55,208]];
const countText = n => n.toLocaleString('en-US');
const proportion = n => n > 0 && n < .00005 ? '<0.01%' : pct(n);
let comparing = false, edges = false, differences = false, locked = false;
let reference, leftLayer, rightLayer, attached, regionIndex;
let voteCounts, regions;

function setupScience() {
  maskProfiles.enableExport((kind,rows,table)=>{
    download(current.id+'-class-'+kind+'-'+table,rows.map(r=>({
      image_id:current.id, experiment_id:catalog.experiment.experiment_id, ...r
    })));
  });
  for (const selector of ['#leftSlot', '#rightSlot']) {
    for (const s of slots) $(selector).add(new Option('Mask '+s, s));
  }
  $('#compare').onclick = () => { comparing = true; updateView(); };
  $('#inspect').onclick = () => { comparing = false; updateView(); };
  $('#leftSlot').onchange = e => {
    const next = e.target.value;
    if (next === selected) selectMask(reference);
    else { reference = next; updateView(); }
  };
  $('#rightSlot').onchange = e => selectMask(e.target.value);
  $('#edges').onclick = () => { edges = !edges; updateView(); };
  $('#differences').onclick = () => { differences = !differences; updateView(); };
  $('#locator').onsubmit = e => {
    e.preventDefault();
    focusPixel($('#goCol').valueAsNumber, $('#goRow').valueAsNumber);
  };
  $('#region').onclick = () => {
    const [x,y] = regions[regionIndex];
    focusPixel(x,y);
    regionIndex = (regionIndex+1) % regions.length;
  };
  $('#attach').onclick = () => {
    attached = [...cursor];
    showPoint();
    edit();
  };
  $('#recall').onclick = () => focusPixel(...attached);
  $('#detach').onclick = () => { attached = null; showPoint(); edit(); };
  $('#report').onclick = caseReport;
  $('#structureCSV').onclick = () => download(current.id+'-structure',
    slots.map(s=>({image_id:current.id, label:s, bits:current.bits, ...current.structure[s]})));
}

function showStructure() {
  const data = current.structure;
  const {dx_um:dx, dy_um:dy} = data.A;
  const flagged = slots.filter(s=>data[s].lam_flag || data[s].gis_flag);
  $('#structureFlags').textContent = flagged.length ? '· Inspect '+flagged.join(', ') : '· A–D';
  $('#structureInfo').textContent = dx == null ? 'Pixel size unavailable. Physical measurements are omitted.'
    : 'Pixel size · '+(1000*dx).toFixed(3)+' × '+(1000*dy).toFixed(3)+' nm (x × y)';
  const body = $('#structureTable tbody');
  body.replaceChildren();
  function row(title, read) {
    const tr = body.insertRow();
    const heading = document.createElement('th');
    heading.scope = 'row';
    heading.textContent = title;
    tr.append(heading);
    for (const s of slots) {
      const cell = tr.insertCell();
      const value = read(data[s]);
      cell.textContent = value ?? '—';
      if (value === 'Flag') cell.className = 'flag';
    }
  }
  for (const [key,label] of [['lam','Lamella'],['gis','GIS']]) {
    row(label+' Dice · own / peers', r=>r[key+'_own'] == null ? null :
      r[key+'_own'].toFixed(3)+' / '+r[key+'_peers'].toFixed(3));
    row(label+' outlier', r=>['No flag','Flag'][r[key+'_flag']]);
  }
  row('Film span · columns', r=>r.span_cols);
  row('GIS below 0.25 µm · columns', r=>r.low_cols);
  row('Exposed lamella · columns', r=>r.exposed_cols);
  row('Lower-edge defects · columns', r=>r.edge_cols);
  row('Supported columns', r=>r.supported_cols);
  row('Supported share', r=>r.gis == null ? null : proportion(r.gis));
  row('Total defect area · µm²', r=>r.defect_um2?.toFixed(4));
  row('SEM boundary samples', r=>r.samples);
  row('Signed SEM contrast', r=>r.local?.toFixed(6));
}

function initScience() {
  showStructure();
  const {width:w,height:h} = maps.raw;
  maskProfiles.load(maps.labels,maps.raw,(slot,x,y,region,scroll)=>{
    comparing=edges=differences=showHeat=false;
    selectMask(slot);
    if (region) {
      // Fit the whole dispute with context while keeping the probe on a real pixel.
      const {x0,x1,y0,y1} = region;
      const fit = Math.min(w/(x1-x0+13),h/(y1-y0+13));
      const zoom = 2**Math.max(0,Math.min(5,Math.floor(Math.log2(fit))));
      focusPixel(x,y,zoom,(x0+x1+1)/2,(y0+y1+1)/2);
    } else focusPixel(x,y);
    if (scroll) $('#raw').scrollIntoView({block:'center'});
  }, current.vacuum);
  reference = null;
  leftLayer = rightLayer = null;
  $('#goRow').max = h-1;
  $('#goCol').max = w-1;
  $('#locator').reset();
  // Rank grid cells by total dissent. Within a cell choose an actual
  // split pixel with the largest vote split, never a synthetic centroid.
  const nx = Math.min(8,w), ny = Math.min(8,h);
  const grid = Array.from({length:nx*ny}, () => ({weight:0, peak:0}));
  voteCounts = [0,0,0,0];
  for (let i=0; i<maps.disagreement.length; i++) {
    const votes = maps.disagreement[i];
    voteCounts[votes]++;
    if (!votes) continue;
    const x = i % w, y = Math.floor(i/w);
    const cell = grid[Math.floor(y*ny/h)*nx + Math.floor(x*nx/w)];
    cell.weight += votes;
    if (votes > cell.peak) { cell.peak = votes; cell.point = [x,y]; }
  }
  regions = grid.filter(cell=>cell.peak).sort((a,b)=>b.weight-a.weight).map(cell=>cell.point);
  regionIndex = 0;
  $('#region').disabled = !regions.length;
  $('#region').title = 'Cycle through up to 64 image regions by total disagreement across all four masks';
  const split = w*h - voteCounts[0];
  $('#voteSummary').textContent = countText(split)+' split pixels · '+proportion(split/(w*h))+' of image';
  $('#voteKey').innerHTML = [1,2,3].map(v =>
    '<span><i style="background:rgb('+splitColors[v].join(',')+')"></i>'+
    v*25+'% · '+countText(voteCounts[v])+'</span>').join('');
  $('#voteKey').title = 'Pixel disagreement level and number of pixels at that level';
}

function focusPixel(x,y,magnification=8,centerX=x+.5,centerY=y+.5) {
  scale = magnification;
  cx = centerX;
  cy = centerY;
  cursor = [x,y];
  locked = true;
  maskProfiles.setColumn(x);
  $('#goRow').value = y;
  $('#goCol').value = x;
  draw();
}

function restorePoint(saved) {
  const {row, column} = saved || {};
  attached = Number.isInteger(row) && Number.isInteger(column) &&
    row >= 0 && column >= 0 && row < maps.raw.height && column < maps.raw.width ?
    [column,row] : null;
  showPoint();
}

function showPoint() {
  $('#attachment').hidden = !attached;
  $('#recall').textContent = attached ? 'Row '+attached[1]+' · Col '+attached[0] : '';
}

function reviewPoint() {
  if (!attached) return {row:'',column:'',pixel_disagreement:'',pixel_labels:''};
  const [column,row] = attached;
  const i = row*maps.raw.width+column;
  return {row,column,pixel_disagreement:maps.disagreement[i]/4,
    pixel_labels:slots.map(s=>s+' '+classes[maps.labels[s][i]]).join(' | ')};
}

// Build layers only when comparison controls change, never while moving the cursor.
function overlayFor(slot, other) {
  if (!edges && !other) return maps[slot];
  const {width:w,height:h} = maps.raw;
  const layer = document.createElement('canvas');
  layer.width = w;
  layer.height = h;
  const ctx = layer.getContext('2d');
  const pixels = ctx.createImageData(w,h);
  const ids = maps.labels[slot];
  for (let i=0; i<ids.length; i++) {
    const v = ids[i];
    if (other && v === other[i]) continue;
    if (edges && (i%w === 0 || v === ids[i-1]) && (i%w === w-1 || v === ids[i+1])
        && (i<w || v === ids[i-w]) && (i>=ids.length-w || v === ids[i+w])) continue;
    const j = i*4;
    pixels.data[j] = colors[v][0];
    pixels.data[j+1] = colors[v][1];
    pixels.data[j+2] = colors[v][2];
    pixels.data[j+3] = 255;
  }
  ctx.putImageData(pixels,0,0);
  return layer;
}

function updateView() {
  if (!current || !selected) return;
  if (!reference) reference = active().rows.find(r=>r.label !== selected).label;
  const only = comparing && differences;
  rightLayer = overlayFor(selected, only && maps.labels[reference]);
  leftLayer = comparing ? overlayFor(reference, only && maps.labels[selected]) : null;
  for (const [id,on] of Object.entries({compare:comparing,inspect:!comparing,edges,
    differences,heat:showHeat})) $('#'+id).setAttribute('aria-pressed',on);
  for (const id of ['rawLabel','overlayLabel','heat']) $('#'+id).hidden = comparing;
  for (const id of ['leftSlot','rightSlot','pairInfo','differences']) $('#'+id).hidden = !comparing;
  $('#leftSlot').value = reference;
  $('#rightSlot').value = selected;
  $('#rawLabel').textContent = showHeat ? 'SEM + disagreement' : 'Original SEM';
  $('#heatInfo').hidden = comparing || !showHeat;
  $('#heatLabel').textContent = comparing ? 'Left' : showHeat ? '4 masks' : '';
  $('#raw').setAttribute('aria-label',comparing ? 'Left mask '+reference : $('#rawLabel').textContent);
  $('#overlay').setAttribute('aria-label','SEM with mask '+selected);
  $('#tileHint').textContent = comparing ? 'Select a mask for the right panel' : 'Select to overlay';
  for (const s of slots) $('#tile'+s).classList.toggle('reference',comparing && reference===s);
  if (comparing) {
    const left = maps.labels[reference], right = maps.labels[selected];
    let delta = 0;
    for (let i=0; i<left.length; i++) if (left[i] !== right[i]) delta++;
    $('#differenceCount').textContent = reference+' vs '+selected+' · '+countText(delta)+
      (delta === 1 ? ' pixel differs' : ' pixels differ');
    $('#pairDetail').textContent = proportion(delta/left.length)+' of full image · '+
      (only ? 'Matching labels hidden' : 'All labels');
  }
  showEvidence();
  draw();
}

function showEvidence() {
  const body = $('#metrics tbody');
  body.replaceChildren();
  for (const slot of slots) {
    const r = active().rows.find(row=>row.label===slot);
    const tr = body.insertRow();
    tr.className = slot===selected ? 'primary' : comparing && slot===reference ? 'secondary' : '';
    const head = document.createElement('th');
    head.scope = 'row';
    head.textContent = slot;
    tr.append(head);
    for (const key of ['peer','contrast','coverage','continuity','components','lamella_px','defect_px']) {
      const cell = tr.insertCell();
      const v = r[key];
      const fraction = key==='coverage' || key==='continuity';
      if (!Number.isFinite(v) || (fraction && !r.lamella_px)) cell.textContent = '—';
      else if (fraction || key==='peer' || key==='contrast') {
        const bar = document.createElement('div');
        bar.className = 'bar';
        bar.style.setProperty('--width',pct(Math.max(0,Math.min(1,v))));
        bar.textContent = fraction ? pct(v) : fmt(v);
        cell.append(bar);
      } else cell.textContent = countText(v);
    }
  }
}

function caseReport() {
  // Serialize a static page from the visible panels. Only the saved choice and
  // attached pixel are included. Free text and unsaved decisions stay local.
  const page = document.implementation.createHTMLDocument('CryoTrust · '+current.id);
  page.documentElement.lang = 'en';
  const encoding = page.createElement('meta');
  encoding.setAttribute('charset','utf-8');
  page.head.prepend(encoding);
  const meta = page.createElement('meta');
  meta.name = 'viewport';
  meta.content = 'width=device-width,initial-scale=1';
  page.head.append(meta);
  const style = page.createElement('style');
  style.textContent = `
    *{box-sizing:border-box}body{font:14px/1.5 system-ui,sans-serif;color:#172a47;margin:30px auto;padding:0 20px;max-width:1030px}
    h1,h2,p{margin:6px 0}h2{font-size:18px}small{color:#345792;font-weight:bold}
    .pair,.tiles{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
    .tiles{grid-template-columns:repeat(4,1fr)}figure{margin:0}img{display:block;width:100%}
    figcaption{font-size:13px;font-weight:600;margin-bottom:4px}
    table{width:100%;border-collapse:collapse;text-align:right;font-size:12px}
    td,th{border-bottom:1px solid #ccd5e3;padding:6px}th:first-child{text-align:left}
    footer{margin-top:14px;padding-top:10px;border-top:1px solid #ccd5e3;font-size:12px}
    #legend,#voteKey{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;margin:8px 0}
    i{display:inline-block;width:10px;height:10px;margin-right:4px}
    @media(max-width:560px){.pair{grid-template-columns:1fr}.tiles{grid-template-columns:1fr 1fr}section{overflow:auto}}
    @media print{body{margin:0;padding:0;font-size:10px}h1{font-size:17px}h2{font-size:13px}
      table,footer,#legend,#voteKey,figcaption{font-size:9px}td,th{padding:3px}
      .pair,.tiles{margin:6px 0;gap:8px}figure,table{break-inside:avoid}i{print-color-adjust:exact}}
  `;
  page.head.append(style);
  const add = (tag, text, parent=page.body) => {
    const node = page.createElement(tag);
    node.textContent = text;
    parent.append(node);
    return node;
  };
  const saved = reviews[reviewKey(current.id)];
  const {width:w,height:h} = maps.raw;
  const bounds = (center,size) => Math.floor(center-size/scale/2)+'–'+
    (Math.ceil(center+size/scale/2)-1);
  add('small','CRYOTRUST   /   DISCOVERY IN FOCUS   /   DATASET 3');
  add('h1',current.id+' · '+$('#method').selectedOptions[0].text);
  add('p',current.batch+' · '+$('#spec').textContent+' · Run '+catalog.run_id+
    (current.local ? ' · Local preview' : ' · Saved evidence'));
  add('p','Experiment '+catalog.experiment.experiment_id+' · '+methodInfo(method).version+
    ' · '+methodInfo(method).direction+' first');
  if (!$('#depthWarning').hidden) add('strong',$('#depthWarning').textContent);
  add('p','Saved decision · '+(saved ? saved.choice+' · '+saved.timestamp : 'None')+
    (Number.isInteger(saved?.row) ? ' · Attached pixel ('+saved.row+', '+saved.column+')' : ''));
  add('p','Crop · Rows '+bounds(cy,h)+' · Columns '+bounds(cx,w)+' · Zero-based, inclusive · '+
    scale+'× · '+(edges?'Edges':'Fill')+' · '+$('#alpha').value+'% opacity');
  function panels(keys,names,group) {
    const panel = add('div','');
    panel.className = group;
    keys.forEach((key,i)=>{
      const figure = add('figure','',panel);
      add('figcaption',names[i],figure);
      const img = add('img','',figure);
      img.alt = names[i];
      img.src = canvases[key].toDataURL('image/png');
    });
  }
  panels(['raw','overlay'],[comparing ? 'Mask '+reference : $('#rawLabel').textContent,
    'Mask '+selected+' · Overlay'],'pair');
  if (comparing) add('p',$('#differenceCount').textContent+' · '+$('#pairDetail').textContent);
  if (!comparing && showHeat) {
    add('small','Disagreement level · Pixel count across the full image');
    page.body.append($('#voteKey').cloneNode(true));
  }
  if (!$('#balance').hidden) {
    add('h2','50/40/10 · Weighted score differences');
    for (const row of $('#balancePlot').children) {
      add('p',row.firstChild.textContent+(row.querySelector('b') ? '  '+row.querySelector('b').textContent : ''));
    }
    add('p',$('#scaleNote').textContent);
  }
  const ranks = active().rows;
  panels(slots,slots.map(s=>{
    const r = ranks.find(row=>row.label===s);
    return s+' · '+(r.tied_first?'Tied lead':'Rank '+r.rank)+' · '+
      scoreText(r);
  }),'tiles');
  page.body.append($('#legend').cloneNode(true));
  if (cursor) add('p',($('#offsetInfo').hidden ? 'Pixel · ' : 'Outside crop · ')+
    Array.from($('#probe').children,n=>n.textContent).join(' · '));
  add('h2','Full-image measurements');
  add('p','Top-two gap '+$('#gap').textContent+' · Mean disagreement '+$('#mean').textContent+
    ' · '+$('#voteSummary').textContent);
  add('section','').append($('#metrics').cloneNode(true));
  add('h2','Structural diagnostics');
  add('section','').append($('#structureEvidence').cloneNode(true));
  const profile=maskProfiles.reading();
  const className = {1:'GIS coating',3:'Cracks and holes',4:'Vacuum'}[profile.class_id];
  add('h2',className+' · Column '+profile.column);
  add('p',slots.map(s=>s+' '+countText(profile[s+'_px'])+' px').join(' · ')+
    ' · '+countText(profile.disputed_px)+' disputed pixels in this column.');
  add('p','Counts include all labeled segments along the full source column. They do not establish physical thickness or damage.');
  if (profile.class_id===4) {
    add('h2','Vacuum consistency · Full image');
    for (const row of maskProfiles.vacuumRows()) {
      add('p','Mask '+row.label+' · '+(row.vacuum_px ?
        countText(row.vacuum_px)+' px · Mean '+row.mean.toFixed(5)+' · SD '+row.sd.toFixed(5)+
        ' · '+countText(row.disputed_vacuum_px)+' disputed vacuum pixels' : 'No vacuum'));
    }
    add('p',$('#vacuumNote').textContent);
  }
  if (!$('#featurePanel').hidden) add('section','').append($('#featurePanel').cloneNode(true));
  if (active().missing) add('p','No lamella in any mask. Review manually.');
  add('p','A split pixel has at least two different labels. Pixel disagreement is the fraction of votes outside the most common class. Agreement alone cannot establish correctness.');
  const footer = add('footer','Image and masks adapted from Berger and Darrow. Displayed with scaling, cropping, colors and overlays. ');
  add('a','Dataset 3 v1',footer).href = 'https://zenodo.org/records/24786597';
  add('a',' · CC BY 4.0',footer).href = 'https://creativecommons.org/licenses/by/4.0/';
  saveFile(current.id+'-'+method+'-report.html','<!doctype html>\n'+page.documentElement.outerHTML,'text/html');
}
