'use strict';

// Shared guidance depends only on raw bit depth. Never load evaluation outcomes.
const depthAdvice = '16-bit · Rankings may be less reliable. Check boundaries and vacuum against the SEM.';

function showDepthWarning(bits, detail='') {
  const note = document.getElementById('depthWarning');
  note.hidden = Number(bits)!==16;
  note.textContent = note.hidden ? '' : depthAdvice + detail;
}

// Class 3 membership is disputed when 1–3 of the four masks mark a pixel.
// Consume the temporary bitmap (1 = pending, 2 = visited). The masks stay untouched.
function defectRegions(bitmap, width, height, count) {
  const queue = new Uint32Array(count);
  const result = [];
  let end = 0;
  for (let seed = 0; seed < bitmap.length && end < count; seed++) {
    if (bitmap[seed] !== 1) continue;
    const start = end;
    bitmap[seed] = 2;
    queue[end++] = seed;
    let x0 = width, y0 = height, x1 = 0, y1 = 0;
    let bottom = seed, left = seed, span = 0;
    for (let head = start; head < end; head++) {
      const i = queue[head], x = i % width, y = Math.floor(i / width);
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x);
      y0 = Math.min(y0, y);
      if (y > y1 || (y === y1 && i < bottom)) bottom = i;
      y1 = Math.max(y1, y);
      // A contiguous horizontal run always belongs to a single component.
      if (!x || !bitmap[i-1]) {
        let n = 1;
        while (x+n < width && bitmap[i+n]) n++;
        if (n > span || (n === span && i < left)) { left = i; span = n; }
      }
      // Eight neighbors, clipped on both axes to prevent row wrapping.
      for (let v = Math.max(0,y-1); v <= Math.min(height-1,y+1); v++) {
        for (let u = Math.max(0,x-1); u <= Math.min(width-1,x+1); u++) {
          const j = v*width+u;
          if (bitmap[j] !== 1) continue;
          bitmap[j] = 2;
          queue[end++] = j;
        }
      }
    }
    // A hollow or concave region can have an undisputed center. Probe a member.
    const pixels = queue.subarray(start, end);
    let center = seed, best = Infinity;
    for (const i of pixels) {
      const d = (2*(i%width)-x0-x1)**2 + (2*Math.floor(i/width)-y0-y1)**2;
      if (d < best || (d === best && i < center)) { center = i; best = d; }
    }
    result.push({pixels, area:pixels.length, x0,y0,x1,y1, span,
      points:{center, top:seed, bottom, left, right:left+span-1}});
  }
  return result.sort((a,b)=>b.area-a.area || a.points.top-b.points.top);
}

// Source coordinates, class IDs and display measurements only. No scores or reference data.
const maskProfiles = (() => {
  const host = document.getElementById('profiles');
  const find = selector => host.querySelector(selector);
  const letters = [...'ABCD'];
  host.innerHTML = `
    <div class="profileBar">
      <h2>Mask profiles</h2>
      <div role="group" aria-label="Profile class">
        <button id="profileGIS" aria-pressed="true">GIS coating</button>
        <button id="profileDefect" aria-pressed="false">Cracks &amp; holes</button>
        <button id="profileVacuum" aria-pressed="false">Vacuum</button>
      </div>
    </div>
    <p id="profileSummary" aria-live="polite"></p>
    <div id="defectInspector" role="group" aria-label="Disputed crack and hole regions" hidden>
      <div class="profileBar">
        <strong>Disputed regions</strong>
        <div class="defectNav">
          <button id="defectPrev" aria-label="Previous region">‹</button>
          <select id="defectSelect" aria-label="Disputed region"></select>
          <button id="defectNext" aria-label="Next region">›</button>
        </div>
      </div>
      <div class="defectBody">
        <canvas id="defectCrop" width="400" height="300" aria-label="SEM crop with selected dispute in pink and inspection point in white"></canvas>
        <div aria-live="polite">
          <strong id="defectArea"></strong>
          <p id="defectBounds"></p>
          <p id="defectWidth"></p>
          <p id="defectCounts"></p>
          <div class="defectNav" id="defectProbes">
            <button id="defectCenter" data-point="center">Center</button>
            <button id="defectTop" data-point="top">Top</button>
            <button id="defectBottom" data-point="bottom">Bottom</button>
            <button id="defectLeft" data-point="left">Run start</button>
            <button id="defectRight" data-point="right">Run end</button>
          </div>
          <button id="defectFocus">View on SEM ↑</button>
        </div>
      </div>
      <p>Pink marks one connected disagreement, including diagonal neighbors. The white ring marks a disputed pixel. Extents describe mask differences only.</p>
    </div>
    <div id="vacuumInspector" role="group" aria-label="Vacuum consistency" hidden>
      <div class="profileBar">
        <strong>Vacuum consistency</strong>
        <div class="vacuumNav">
          <button id="vacuumFull" aria-pressed="true">Full image</button>
          <button id="vacuumPrev" aria-label="Previous vacuum split">‹</button>
          <button id="vacuumNext" aria-label="Next vacuum split">Next split ›</button>
        </div>
      </div>
      <p id="vacuumLocation" aria-live="polite"></p>
      <div id="vacuumCards"></div>
      <p class="vacuumLegend"><span>Shared vacuum</span><span>Disputed vacuum in this mask</span></p>
      <p id="vacuumNote">Full-image statistics use original SEM intensities scaled between the 1st and 99th percentiles and clipped to 0–1. Lower standard deviation (SD) means more uniform intensity. Uniformity alone cannot establish mask quality.</p>
      <button id="vacuumCSV" hidden>Vacuum CSV ↓</button>
    </div>
    <div id="profileRows"></div>
    <div class="profileAxis"><span>0</span><label for="profileColumn">Column <output id="profileX"></output></label><span id="profileEnd"></span></div>
    <input type="range" min="0" step="1" id="profileColumn" aria-label="Source column">
    <div class="profileBar">
      <span id="profileScale"></span>
      <div>
        <button id="defectCSV" hidden>Region CSV ↓</button>
        <button id="profileCSV" hidden>Column CSV ↓</button>
        <button id="profileSplit" title="Visit one disputed pixel in each band of adjacent columns">Next split</button>
      </div>
    </div>
    <p id="profileHelp" role="status">Height counts labeled pixels per column, including separate segments. Select a plot to inspect that column on the SEM. The counts do not measure physical thickness or confirm damage.</p>`;
  const slider = find('#profileColumn');
  const tracks = letters.map(letter => {
    const row = document.createElement('div');
    row.className = 'profileRow';
    row.innerHTML = '<strong>'+letter+'</strong><button class="profileTrack"><canvas aria-hidden="true"></canvas><i></i></button><span class="profileValue"></span>';
    find('#profileRows').append(row);
    const button = row.querySelector('button');
    button.setAttribute('aria-label','Inspect mask '+letter+' at selected column');
    button.onclick = event => {
      if (event.detail) {
        const rect = button.getBoundingClientRect();
        setColumn(Math.floor(width*(event.clientX-rect.left)/rect.width));
      }
      // Select an actual class pixel even when there are disjoint segments.
      const x = slider.valueAsNumber;
      let remaining = Math.ceil(columns[letter][x]/2);
      if (!remaining) {
        find('#profileHelp').textContent = 'Mask '+letter+' has no '+name()+' pixels at column '+x+'. Choose a colored column or another mask.';
        return;
      }
      for (let y=0; y<height; y++) {
        if (labels[letter][y*width+x]===kind && --remaining===0) {
          inspect(letter,x,y);
          break;
        }
      }
    };
    return {letter, canvas:row.querySelector('canvas'), value:row.querySelector('span')};
  });
  const help = find('#profileHelp').textContent;
  let labels, width, height, columns, disputed, splits, splitIndex, kind, inspectPoint;
  const name = () => ({1:'coating',3:'crack or hole',4:'vacuum'})[kind];

  // Class 4 previews share a crop. The server measures intensity on the source
  // TIFF because the browser's 16-bit preview has already been quantized.
  const vacuumPanel = find('#vacuumInspector');
  let vacuum, votes4, counts4, split4;
  const cards = letters.map(letter=>{
    const card = document.createElement('button');
    card.id = 'vacuum'+letter;
    card.className = 'vacuumCard';
    card.innerHTML = '<canvas width="360" height="240" aria-hidden="true"></canvas>'+
      '<strong></strong><span></span><span></span>';
    card.onclick = ()=>{
      if (split4 < 0) return;
      const [,x,y] = splits[split4];
      setColumn(x);
      inspectPoint(letter,x,y,null,true);
      const label = labels[letter][y*width+x]===4 ? 'marks vacuum' : 'has another label';
      find('#profileHelp').textContent = 'Mask '+letter+' '+label+' at row '+y+', column '+x+'.';
    };
    find('#vacuumCards').append(card);
    return card;
  });
  function clearVacuum() {
    vacuumPanel.hidden = true;
    votes4 = counts4 = null;
    split4 = -1;
    find('#vacuumLocation').textContent = '';
    for (const card of cards) {
      card.firstChild.width = 360;
      for (const element of card.querySelectorAll('strong,span')) element.textContent = '';
    }
  }
  function vacuumRows() {
    if (kind!==4 || !counts4) return [];
    return letters.map(label=>{
      const {pixels,mean,sd} = vacuum[label];
      return {class_id:4,label,vacuum_px:pixels,disputed_vacuum_px:counts4[label],
        mean:mean ?? '',sd:sd ?? '',normalization:'p01-p99 clipped'};
    });
  }
  function showVacuum() {
    vacuumPanel.hidden = false;
    find('#vacuumPrev').disabled = find('#vacuumNext').disabled = !splits.length;
    vacuumRows().forEach((row,i)=>{
      const card = cards[i];
      const [heading,mean,area] = card.querySelectorAll('strong,span');
      heading.textContent = row.label+' · '+(row.vacuum_px ? 'SD '+row.sd.toFixed(5) : 'No vacuum');
      mean.textContent = row.vacuum_px ? 'Mean '+row.mean.toFixed(5) : 'SD unavailable';
      area.textContent = row.vacuum_px.toLocaleString('en-US')+' px\n'+
        row.disputed_vacuum_px.toLocaleString('en-US')+' disputed';
    });
    drawVacuum(-1);
  }
  function drawVacuum(index) {
    split4 = index;
    const zoomed = index>=0;
    const [,x,y] = zoomed ? splits[index] : [null,width/2,height/2];
    if (zoomed) setColumn(x);
    find('#vacuumFull').setAttribute('aria-pressed',!zoomed);
    find('#vacuumLocation').textContent = zoomed ?
      'Band '+(index+1)+' of '+splits.length+' · Row '+y+', column '+x+' · Select a mask to inspect this point.' :
      (splits.length ? 'Use the arrows to compare the same disputed location in all four masks.' :
        'No disputed vacuum pixels.');
    // Letterbox each crop without stretching. Sample label and source at the
    // same pixel centers, including along the edge of the image.
    const scale = zoomed ? 4 : Math.min(360/width,240/height);
    const dx = zoomed ? 180-(x+.5)*scale : (360-width*scale)/2;
    const dy = zoomed ? 120-(y+.5)*scale : (240-height*scale)/2;
    const ctx = cards[0].firstChild.getContext('2d',{willReadFrequently:true});
    ctx.clearRect(0,0,360,240);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(source,dx,dy,width*scale,height*scale);
    const raw = ctx.getImageData(0,0,360,240);
    const shared = [153,103,250], disputedColor = [255,162,22];
    cards.forEach((card,k)=>{
      card.disabled = !zoomed;
      const target = card.firstChild.getContext('2d');
      const layer = target.createImageData(360,240);
      layer.data.set(raw.data);
      const mask = labels[letters[k]];
      for (let v=0; v<240; v++) {
        const row = Math.floor((v+.5-dy)/scale);
        if (row<0 || row>=height) continue;
        for (let u=0; u<360; u++) {
          const col = Math.floor((u+.5-dx)/scale);
          if (col<0 || col>=width) continue;
          const i = row*width+col;
          if (mask[i]!==4) continue;
          const color = votes4[i]===4 ? shared : disputedColor;
          const offset = (v*360+u)*4;
          for (let c=0;c<3;c++) layer.data[offset+c] = .35*raw.data[offset+c]+.65*color[c];
        }
      }
      target.putImageData(layer,0,0);
      if (zoomed) {
        target.beginPath();
        target.arc(180,120,13,0,Math.PI*2);
        target.strokeStyle='#142941';
        target.lineWidth=6;
        target.stroke();
        target.strokeStyle='white';
        target.lineWidth=3;
        target.stroke();
      }
    });
  }
  function moveVacuum(step) {
    const start = split4<0 && step<0 ? 0 : split4;
    drawVacuum((start+step+splits.length)%splits.length);
  }
  find('#vacuumNext').onclick = ()=>moveVacuum(1);
  find('#vacuumPrev').onclick = ()=>moveVacuum(-1);
  find('#vacuumFull').onclick = ()=>drawVacuum(-1);

  // Only the current image's disputed class-3 pixels are retained.
  const panel = find('#defectInspector'), picker = find('#defectSelect');
  let source, regions = [], probe;
  function clearRegions() {
    regions = [];
    panel.hidden = find('#defectCSV').hidden = true;
    find('#defectFocus').textContent = 'View on SEM ↑';
    picker.replaceChildren();
    const crop = find('#defectCrop');
    crop.getContext('2d').clearRect(0,0,crop.width,crop.height);
    for (const id of ['Area','Bounds','Width','Counts']) find('#defect'+id).textContent = '';
  }
  function showRegions(bitmap, count) {
    regions = defectRegions(bitmap,width,height,count);
    regions.forEach((r,i)=>picker.add(new Option((i+1)+' / '+regions.length+' · '+r.area+' px',i)));
    panel.hidden = false;
    find('#defectCSV').hidden = !find('#defectCSV').onclick;
    picker.disabled = find('#defectPrev').disabled = find('#defectNext').disabled = regions.length===1;
    chooseRegion(0);
  }
  function regionReading(r,index) {
    const row = {region:index+1, class_id:3, disputed_px:r.area,
      row_min:r.y0, row_max:r.y1, column_min:r.x0, column_max:r.x1,
      widest_run_px:r.span, touches_frame:!r.x0 || !r.y0 || r.x1===width-1 || r.y1===height-1};
    for (const [key,i] of Object.entries(r.points)) {
      row[key+'_row'] = Math.floor(i/width);
      row[key+'_column'] = i%width;
    }
    for (const s of letters) {
      let n = 0;
      for (const i of r.pixels) if (labels[s][i]===3) n++;
      row[s+'_px'] = n;
    }
    return row;
  }
  function chooseRegion(index) {
    picker.selectedIndex = (index+regions.length)%regions.length;
    const r = regions[picker.selectedIndex];
    const {x0,x1,y0,y1} = r;
    const row = regionReading(r,picker.selectedIndex);
    find('#defectArea').textContent = r.area+' px · Box '+(x1-x0+1)+' × '+(y1-y0+1)+' px';
    find('#defectBounds').textContent = 'Rows '+y0+'–'+y1+' · Columns '+x0+'–'+x1+
      (row.touches_frame ? ' · Touches frame' : '');
    find('#defectWidth').textContent = 'Widest horizontal run · '+r.span+' px at row '+Math.floor(r.points.left/width);
    find('#defectCounts').textContent = 'Class 3 pixels · '+letters.map(s=>s+' '+row[s+'_px']).join(' · ');
    visit('center');
  }
  function drawCrop(r,x,y) {
    const canvas = find('#defectCrop'), ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    const scale = Math.min(w/(r.x1-r.x0+13), h/(r.y1-r.y0+13), 16);
    const dx = (w-(r.x0+r.x1+1)*scale)/2, dy = (h-(r.y0+r.y1+1)*scale)/2;
    ctx.clearRect(0,0,w,h);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(source,dx,dy,width*scale,height*scale);
    ctx.fillStyle = 'rgba(255,45,94,.74)';
    for (const i of r.pixels) {
      ctx.fillRect(dx+(i%width)*scale,dy+Math.floor(i/width)*scale,Math.max(1,scale),Math.max(1,scale));
    }
    ctx.beginPath();
    ctx.arc(dx+(x+.5)*scale,dy+(y+.5)*scale,12,0,Math.PI*2);
    ctx.lineWidth = 6;
    ctx.strokeStyle = '#142941';
    ctx.stroke();
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'white';
    ctx.stroke();
  }
  function visit(key, scroll=false) {
    probe = key;
    const region = regions[picker.selectedIndex];
    const i = region.points[key], x = i%width, y = Math.floor(i/width);
    const letter = letters.find(s=>labels[s][i]===3);
    for (const button of find('#defectProbes').children)
      button.setAttribute('aria-pressed',button.dataset.point===key);
    drawCrop(region,x,y);
    find('#defectFocus').textContent = 'View on SEM · ('+y+', '+x+') ↑';
    // Keep the overview fitted to the region. Zoom into individual endpoints.
    inspect(letter,x,y,key==='center' ? region : null,scroll);
  }
  picker.onchange = ()=>chooseRegion(picker.selectedIndex);
  find('#defectPrev').onclick = ()=>chooseRegion(picker.selectedIndex-1);
  find('#defectNext').onclick = ()=>chooseRegion(picker.selectedIndex+1);
  for (const button of find('#defectProbes').children) button.onclick = ()=>visit(button.dataset.point);
  find('#defectFocus').onclick = ()=>visit(probe,true);

  function setColumn(x) {
    if (!labels) return;
    slider.value = Math.max(0,Math.min(width-1,x));
    const column = slider.valueAsNumber;
    find('#profileX').textContent = column;
    host.style.setProperty('--position', (column+.5)*100/width+'%');
    for (const t of tracks) t.value.textContent = columns[t.letter][column]+' px';
    find('#profileHelp').textContent = help;
  }
  function inspect(letter,x,y,region=null,scroll=true) {
    setColumn(x);
    inspectPoint(letter,x,y,region,scroll);
    find('#profileHelp').textContent = 'Mask '+letter+' · '+name()+' at row '+y+', column '+x+'. Compare the same point in the SEM and other masks.';
  }
  function render(next) {
    clearRegions();
    clearVacuum();
    kind = next;
    if (kind===4) {
      votes4 = new Uint8Array(width*height);
      counts4 = {A:0,B:0,C:0,D:0};
    }
    const bitmap = kind===3 ? new Uint8Array(width*height) : null;
    find('#profileGIS').setAttribute('aria-pressed',kind===1);
    find('#profileDefect').setAttribute('aria-pressed',kind===3);
    find('#profileVacuum').setAttribute('aria-pressed',kind===4);
    find('#profileSplit').textContent = kind===4 ? 'Inspect split on SEM' : 'Next split';
    disputed=new Uint32Array(width);
    columns = Object.fromEntries(letters.map(s=>[s,new Uint32Array(width)]));
    const splitRows = new Int32Array(width).fill(-1);
    let peak=0, splitPixels=0;
    for (let y=0,i=0; y<height; y++) {
      for (let x=0; x<width; x++,i++) {
        let votes=0;
        for (const s of letters) {
          if (labels[s][i]!==kind) continue;
          votes++;
          peak=Math.max(peak,++columns[s][x]);
        }
        if (votes4) votes4[i] = votes;
        if (votes && votes<4) {
          if (votes4) for (const s of letters) if (labels[s][i]===4) counts4[s]++;
          splitPixels++;
          if (bitmap) bitmap[i] = 1;
          disputed[x]++;
          if (splitRows[x]<0) splitRows[x]=y;
        }
      }
    }
    // One reproducible, genuinely disputed pixel per contiguous band of columns.
    splits=[];
    for (let x=0; x<width;) {
      if (splitRows[x]<0) { x++; continue; }
      const start=x;
      while (x<width && splitRows[x]>=0) x++;
      const col=Math.floor((start+x-1)/2), row=splitRows[col];
      splits.push([letters.find(s=>labels[s][row*width+col]===kind),col,row]);
    }
    splitIndex=0;
    find('#profileSplit').disabled=!splits.length;
    if (bitmap && splitPixels) showRegions(bitmap,splitPixels);
    if (kind===4) showVacuum();
    const total = regions.length ? regions.length+' '+(regions.length===1?'region':'regions')+' · ' : '';
    find('#profileSummary').textContent = !peak ? 'No candidate marks this class.' :
      !splits.length ? 'All four masks agree on the location of this class.' :
      total+splitPixels.toLocaleString('en-US')+' disputed pixels · '+splits.length+' column '+(splits.length===1?'band':'bands')+' to inspect';
    find('#profileScale').textContent = 'Shared scale · '+(peak?'0–'+peak+' px per column':'0 px');
    for (const {letter,canvas} of tracks) {
      canvas.width=width;
      canvas.height=80;
      const ctx=canvas.getContext('2d');
      ctx.fillStyle=({1:'#efac36',3:'#f46b82',4:'#b497ff'})[kind];
      for(let x=0; x<width; x++) {
        const n=columns[letter][x];
        if (n) ctx.fillRect(x,80,1,-Math.max(1,80*n/peak));
      }
    }
    if (!regions.length) setColumn(slider.valueAsNumber);
  }
  function reading(column=slider.valueAsNumber) {
    return {class_id:kind, column, disputed_px:disputed[column],
      ...Object.fromEntries(letters.map(s=>[s+'_px',columns[s][column]]))};
  }
  function enableExport(callback) {
    const button=find('#profileCSV');
    button.hidden=false;
    button.onclick=()=>callback(kind,Array.from({length:width},(_,x)=>reading(x)),'columns');
    find('#defectCSV').onclick=()=>callback(3,regions.map(regionReading),'regions');
    find('#vacuumCSV').hidden=false;
    find('#vacuumCSV').onclick=()=>callback(4,vacuumRows(),'vacuum');
  }
  slider.oninput=()=>setColumn(slider.valueAsNumber);
  find('#profileSplit').onclick=()=>{
    if (kind===4) {
      if (split4<0) drawVacuum(0);
      inspect(...splits[split4]);
    } else inspect(...splits[splitIndex++ % splits.length]);
  };
  find('#profileVacuum').onclick=()=>render(4);
  find('#profileDefect').onclick=()=>render(3);
  find('#profileGIS').onclick=()=>render(1);
  function load(masks,image,callback,stats=null) {
    vacuum=stats;
    find('#profileVacuum').hidden=!vacuum;
    source=image;
    labels=masks;
    width=image.width;
    height=image.height;
    inspectPoint=callback;
    slider.max=width-1;
    slider.value=Math.floor(width/2);
    find('#profileEnd').textContent=width-1;
    render(1);
    host.hidden=false;
  }
  function clear() {
    clearRegions();
    clearVacuum();
    vacuum=source=labels=null;
    host.hidden=true;
    inspectPoint=null;
    columns=disputed=splits=null;
    for (const t of tracks) {
      t.canvas.width=1;
      t.value.textContent='';
    }
    find('#profileSummary').textContent='';
    find('#profileHelp').textContent=help;
  }
  return {load,clear,setColumn,reading,enableExport,vacuumRows};
})();
