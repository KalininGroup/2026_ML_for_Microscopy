'use strict';

// The tour changes only the view. Decisions always require an explicit Save.
function setupDemo() {
  $('#figure').onclick = exportFigure;
  if (!catalog.runs.score) return;
  const start = $('#startDemo'), guide = $('#guide');
  const back = $('#guideBack'), next = $('#guideNext');
  const overview = catalog.ids.includes('img_0015') ? 'img_0015' : catalog.ids[0];
  const stops = [
    [overview, 'Four masks, one image', 'Compare the SEM with each overlay. A–D keep their original identities when the order changes.'],
    ['img_0015', 'Inspect a split pixel', 'Compare the four labels at the marked pixel. A single dissenting candidate gives 25% disagreement.'],
    ['img_0023', 'Inspect an exact tie', 'Check the top two combined scores and their gap. Compare the leaders under Boundary contrast.'],
    ['img_0014', 'Compare the 16-bit image', 'Boundary contrast uses the original intensities. Check its leader against Combined score in the first-ranked masks panel.'],
    ['img_0085', 'Inspect the lower boundary', 'Compare B and D at the marker. Toggle Differences only to isolate pixels with different classes.'],
    [null, 'Compare across images', 'Try a batch filter or open a leader pair. Agreement measures consistency. It cannot establish accuracy.']
  ].filter(([id])=>!id || catalog.ids.includes(id));
  let step = -1, moving = false;
  start.hidden = false;
  function end() {
    step = -1;
    guide.hidden = true;
    start.hidden = false;
  }
  async function go(index) {
    if (moving || index < 0) return;
    if (index >= stops.length) { end(); return; }
    if (!canLeave()) return;
    if (dirty && current) present();
    moving = true;
    start.disabled = back.disabled = next.disabled = true;
    try {
      const [id, title, description] = stops[index];
      if (id) {
        if (!$('#dashboard').hidden) dashboard(false);
        $('#filter').value = 'all';
        $('#find').value = '';
        useMethod(id==='img_0014' ? 'contrast' : 'score');
        await openCase(id);
        if (current?.id!==id) { end(); return; }
        comparing = edges = differences = showHeat = false;
        $('#alpha').value = 55;
        reset();
        selectMask(active().rows[0].label);
        if (id==='img_0015' && index>0) {
          showHeat = true;
          selectMask('A');
        }
        if (index>0 && !$('#jump').hidden) $('#jump').click();
        listCases();
        reveal();
      } else {
        $('#baseline').value = 'score';
        $('#against').value = 'contrast';
        $('#cohortBatch').value = $('#cohortBits').value = '';
        $('#outcome').value = 'all';
        if ($('#dashboard').hidden) dashboard(true);
        else renderDashboard();
      }
      step = index;
      $('#guideProgress').textContent = 'STEP '+(index+1)+' / '+stops.length;
      $('#guideTitle').textContent = title+'  ·  '+(id || catalog.ids.length+' images');
      $('#guideText').textContent = description;
      next.textContent = index===stops.length-1 ? 'Finish' : 'Next →';
      guide.hidden = false;
      start.hidden = true;
      window.scrollTo(0,0);
    } finally {
      moving = false;
      start.disabled = next.disabled = false;
      back.disabled = step<=0;
    }
  }
  start.onclick = ()=>go(0);
  back.onclick = ()=>go(step-1);
  next.onclick = ()=>go(step+1);
  $('#endDemo').onclick = end;
  // Manual case navigation takes the viewer out of the tour.
  document.addEventListener('click', e=>{
    if (step>=0 && !moving && e.target.closest('#cases button,#first,#prev,#next,#caseRows button,#showMethods,#compareAll')) end();
  }, true);
  document.addEventListener('keydown', e=>{ if (e.key==='Escape' && !moving) end(); });
}

function exportFigure() {
  if (!current || !maps) return;
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns,'svg');
  const w = 750, h = Math.round(w*maps.raw.height/maps.raw.width);
  const warn = Number(current.bits)===16;
  const height = h+326+(warn ? 36 : 0);
  svg.setAttribute('viewBox','0 0 1600 '+height);
  svg.setAttribute('width',1600);
  svg.setAttribute('height',height);
  svg.setAttribute('font-family','Arial, sans-serif');
  function add(tag, attrs, label) {
    const el = document.createElementNS(ns, tag);
    for (const [name,value] of Object.entries(attrs)) el.setAttribute(name,value);
    if (label!==undefined) el.textContent = label;
    svg.append(el);
  }
  const text = (x,y,label,size=19,weight=400,color='#253a56') =>
    add('text',{x,y,fill:color,'font-size':size,'font-weight':weight},label);
  const bounds = (center,n)=> Math.floor(center-n/scale/2)+'–'+(Math.ceil(center+n/scale/2)-1);
  const crop = 'Rows '+bounds(cy,maps.raw.height)+'   /   Columns '+bounds(cx,maps.raw.width);
  const exp = catalog.experiment;
  add('title',{},current.id+' · '+methodInfo(method).name+' · SEM and segmentation');
  add('rect',{width:1600,height,fill:'#ffffff'});
  text(40,39,'CRYOTRUST    /    DATASET 3    /    CRYO-FIB SEM',18,700,'#2359c7');
  text(40,86,current.id+'   ·   '+current.batch+'   ·   '+current.bits+'-bit',33,700);
  text(815,47,crop+'   ·   '+scale+'× view',21,600);
  text(815,83,'Zero-based inclusive bounds   ·   '+$('#alpha').value+'% opacity   ·   '+
      (edges?'Edges':'Fill')+(comparing && differences?'   ·   Differences only':''),18);
  const labels = [comparing ? 'Mask '+reference : $('#rawLabel').textContent, 'Mask '+selected+' overlay'];
  ['raw','overlay'].forEach((key,i)=>{
    const x = 40+i*770;
    text(x,132,(i?'(ii)    ':'(i)    ')+labels[i],23,700);
    add('image',{x,y:150,width:w,height:h,href:canvases[key].toDataURL('image/png')});
  });
  const y = 150+h;
  let x = 40;
  function legend(label,fill) {
    add('rect',{x,y:y+23,width:18,height:18,rx:3,fill});
    text(x+27,y+39,label,18,600);
    x += 67+label.length*10;
  }
  classes.forEach((label,i)=>legend(label,palette[i]));
  if (showHeat && !comparing) {
    text(x,y+39,'Dissent',18,600);
    x += 85;
    for (let i=1;i<=3;i++) legend(i*25+'%', 'rgb('+splitColors[i].join(',')+')');
  }
  const item = active();
  text(40,y+79,method+'   ·   Leading mask(s) '+leaders(item)+'   ·   Gap '+gapText(item.gap)+
    '   ·   Full-image mean disagreement '+proportion(item.mean),19,600);
  const marker = cursor ? 'Marker at row '+cursor[1]+', column '+cursor[0] : 'No marker';
  text(40,y+115,'Run '+catalog.run_id+'   /   Experiment '+exp.experiment_id+'   /   '+marker+'   /   Scores refer to the full image.',18);
  text(40,y+149,'Source: Berger & Darrow, Dataset 3 v1   ·   zenodo.org/records/24786597   ·   CC BY 4.0   ·   creativecommons.org/licenses/by/4.0/',17);
  if (warn) text(40,y+185,depthAdvice,18,600,'#733909');
  saveFile(current.id+'-'+method+'-figure.svg',new XMLSerializer().serializeToString(svg),'image/svg+xml');
}
