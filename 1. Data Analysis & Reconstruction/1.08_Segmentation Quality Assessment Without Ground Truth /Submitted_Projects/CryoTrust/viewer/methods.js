'use strict';

// Blind comparisons use only the already validated candidate rows.
const byMethod = new Map();
const outcomeNames = {change:'Different', tie:'Tied', same:'Same', missing:'No lamella'};
const methodInfo = key => catalog.experiment.methods[key];
const identifiers = () => Object.keys(catalog.experiment.methods);
let previousScroll = 0;

function leaders(item) {
  if (item.missing) return '—';
  return item.rows.filter(r=>r.rank===1 || r.tied_first).map(r=>r.label).sort().join(' + ');
}

function result(a, b) {
  if (a.missing || b.missing) return 'missing';
  if (a.rows[0].tied_first || b.rows[0].tied_first) return 'tie';
  return a.rows[0].label===b.rows[0].label ? 'same' : 'change';
}

function useMethod(key) {
  if (key === method) return;
  $('#method').value = key;
  $('#method').dispatchEvent(new Event('change'));
}

function scoreText(row) {
  if (method === 'score' && row.method_score === -1) return 'No lamella';
  const n = row.method_score;
  return Math.abs(n)>=10000 || (n!==0 && Math.abs(n)<.00005) ? n.toExponential(3) : fmt(n);
}

function scoreLength(row, item) {
  if (methodInfo(method).source!=='imported') return Math.max(0,Math.min(100,100*row.method_score));
  // Imported scales may be negative or unbounded. Use their within-case range.
  const best = item.rows[0].method_score, worst = item.rows.at(-1).method_score;
  const scale = Math.max(1, Math.abs(best), Math.abs(worst));
  const span = best/scale - worst/scale;
  return span ? 100*(row.method_score/scale - worst/scale)/span : 100;
}

// Use only the loaded blind run. Never infer a decomposition for an unrelated
// imported score, even if its identifier happens to match a research method.
function scoreTerms(boundary, combined, vacuum) {
  if (!boundary || !combined || boundary.missing || combined.missing) return null;
  const spread = slots.map(s=>vacuum[s]?.sd);
  const peers = slots.map(s=>combined.rows.find(r=>r.label===s).peer);
  if (![...spread,...peers].every(Number.isFinite)) return null;
  const scale = values=>{
    const span = Math.max(...values) - Math.min(...values);
    const mean = values.reduce((a,b)=>a+b,0)/values.length;
    return values.map(x=>span ? (x-mean)/span : 0);
  };
  const sd = scale(spread), dice = scale(peers);
  const parts = {};
  for (const [i,s] of slots.entries()) {
    const b = boundary.rows.find(r=>r.label===s).method_score;
    const total = combined.rows.find(r=>r.label===s).method_score;
    const terms = [.5*b, -.4*sd[i], .1*dice[i]];
    const residual = terms.reduce((a,v)=>a+v,0)-total;
    if (!Number.isFinite(residual) || Math.abs(residual)>1e-12) return null;
    parts[s] = terms;
  }
  return parts;
}

function explainRanking(boundary, combined) {
  const panel = $('#balance');
  panel.hidden = true;
  if (method!=='chelsea_three_way' || !boundary || !combined ||
      methodInfo('boundary_blend').direction!=='higher' || methodInfo(method).direction!=='higher') return;
  const parts = scoreTerms(boundary,combined,current.vacuum);
  if (!parts) return;
  panel.hidden = false;
  const [first, ...others] = combined.rows;
  const a = first.label, picker = $('#challenger');
  picker.replaceChildren(...others.map(r=>new Option('Mask '+r.label,r.label)));
  // Start with the displaced boundary leader if the two methods disagree.
  if (result(boundary,combined)==='change') picker.value = boundary.rows[0].label;
  picker.onchange = ()=>{
    const b = picker.value, other = others.find(r=>r.label===b);
    const plot = $('#balancePlot');
    plot.replaceChildren();
    const delta = first.method_score - other.method_score;
    const signed = v=>(v>0 ? '+' : v<0 ? '−' : '') + gapText(Math.abs(v));
    const heading = document.createElement('div');
    heading.className = 'balanceAxis';
    const state = other.tied_first ? 'Tied' : first.tied_first ? 'Shared lead' : 'Gap';
    heading.textContent = 'Mask '+a+' − '+b+'  ·  '+state+' '+gapText(delta);
    plot.append(heading);
    const terms = ['Boundary · 50%', 'Vacuum · 40%', 'Peer Dice · 10%'];
    terms.forEach((name,i)=>{
      const value = parts[a][i] - parts[b][i];
      const row = document.createElement('div');
      row.className = 'termRow';
      row.textContent = name;
      const track = document.createElement('span'), bar = document.createElement('i');
      track.setAttribute('aria-hidden','true');
      bar.style.width = Math.min(50, Math.abs(value)*100)+'%';
      bar.className = value<0 ? 'negative' : 'positive';
      track.append(bar);
      const number = document.createElement('b');
      number.textContent = signed(value);
      row.append(track,number);
      plot.append(row);
    });
    const raw = s=>gapText(current.vacuum[s].sd);
    $('#scaleNote').textContent = 'Left favors '+b+', right favors '+a+'. Vacuum SD · '+a+' '+raw(a)+
      ' / '+b+' '+raw(b)+'. Scaling across four masks can amplify small differences.';
    $('#inspectPair').textContent = 'Compare '+b+' and '+a;
    $('#inspectPair').onclick = ()=>{
      reference = b;
      comparing = differences = true;
      edges = showHeat = false;
      selectMask(a);
      $('#raw').scrollIntoView({block:'center'});
    };
  };
  picker.onchange();
}

// Match the 16-bit diagnostic. Relative gaps describe separation, never accuracy.
function relativeGap(item) {
  if (item.missing) return null;
  const first = item.rows[0], last = item.rows.at(-1);
  const span = Math.abs(first.method_score-last.method_score);
  return span > first.tie_atol ? item.gap/span : 0;
}

function gapCell(cell,gap,relative) {
  cell.textContent = relative===null ? '—' : gapText(gap);
  if (relative===null) return;
  const bar = document.createElement('span');
  bar.className = 'gapTrack';
  bar.style.setProperty('--share',pct(relative));
  cell.title = 'Relative gap · '+pct(relative);
  cell.setAttribute('aria-label',cell.textContent+' · '+cell.title);
  cell.append(bar);
}

function caseMethods() {
  const lookup = key => current.local ? current.local[key] : byMethod.get(key)?.get(current.id);
  const boundary = lookup('boundary_blend'), combined = lookup('chelsea_three_way');
  const conflict = boundary && combined && result(boundary,combined)==='change';
  showDepthWarning(current.bits, conflict
    ? ' Boundary Blend leads with '+leaders(boundary)+', Chelsea 50/40/10 with '+leaders(combined)+'.'
    : '');
  explainRanking(boundary,combined);
  const panel = $('#methodLeads');
  const picks = new Set();
  let ties = 0;
  panel.replaceChildren();
  for (const key of identifiers()) {
    const item = lookup(key);
    const b = button(methodInfo(key).name, ()=>useMethod(key));
    b.dataset.method = key;
    b.setAttribute('aria-pressed', key===method);
    const badges = document.createElement('span');
    badges.className = 'slotGrid';
    const top = leaders(item);
    const tied = item.rows[0].tied_first;
    if (!item.missing) {
      if (tied) ties++;
      else picks.add(top);
    }
    b.setAttribute('aria-label',methodInfo(key).name+' · '+(item.missing ? 'No lamella' :
      (tied ? 'Tied · ' : 'Leader · ')+top));
    for (const s of slots) {
      const badge = document.createElement('strong');
      badge.textContent = s;
      if (top.includes(s)) badge.className = tied ? 'shared' : 'sole';
      badges.append(badge);
    }
    b.append(badges);
    panel.append(b);
  }
  $('#leadSummary').textContent = active().missing ? 'No lamella · review manually' :
    (picks.size ? picks.size+' distinct first '+(picks.size===1?'choice':'choices') : 'No unique leaders')+
    ' · '+ties+' tied '+(ties===1?'method':'methods');
  const features = Object.entries(catalog.experiment.features);
  $('#featurePanel').hidden = !features.length;
  const table = $('#featureTable');
  table.replaceChildren();
  if (!features.length) return;
  const head = table.insertRow();
  for (const label of ['Measurement', ...slots]) head.insertCell().textContent = label;
  for (const [key,info] of features) {
    const row = table.insertRow();
    const title = row.insertCell();
    title.textContent = info.name+(info.unit?' ('+info.unit+')':'');
    title.title = info.version+' · '+(info.description || key);
    for (const slot of slots) {
      const value = active().rows.find(r=>r.label===slot)['feature_'+key];
      row.insertCell().textContent = String(value);
    }
  }
}

function setupMethods() {
  const saved = catalog.runs.score;
  for (const key of identifiers()) {
    const info = methodInfo(key);
    const name = info.name+(info.source==='imported'?' · '+info.version:'');
    for (const id of ['method','baseline','against']) $('#'+id).add(new Option(name,key));
    if (saved) byMethod.set(key,new Map(catalog.runs[key].map(c=>[c.id,c])));
  }
  $('#compareAll').hidden = $('#showMethods').hidden = !saved;
  if (!saved) return;
  $('#against').value = 'contrast';
  const shortcut = $('#deepReview');
  shortcut.hidden = !(byMethod.has('boundary_blend') && byMethod.has('chelsea_three_way') &&
    saved.some(c=>Number(c.rows[0].bits)===16));
  shortcut.onclick = ()=>{
    $('#baseline').value = 'boundary_blend';
    $('#against').value = 'chelsea_three_way';
    $('#cohortBatch').value = $('#cohortDefect').value = '';
    $('#cohortBits').value = '16';
    $('#outcome').value = 'change';
    renderDashboard();
    $('#outcome').focus();
  };
  const meta = catalog.experiment;
  $('#experiment').textContent = 'Dataset 3  /  Run '+meta.run_id+'  /  '+identifiers().length+' methods';
  $('#exportManifest').onclick = () => saveFile('run-'+meta.run_id+'.json',
    JSON.stringify(meta,null,2),'application/json');
  $('#showMethods').onclick = $('#compareAll').onclick = () => dashboard($('#dashboard').hidden);
  for (const [field,selector] of [['batch','#cohortBatch'],['bits','#cohortBits']]) {
    const unique = new Set(saved.map(c=>c.rows[0][field]));
    for (const value of [...unique].sort((a,b)=>String(a).localeCompare(String(b),'en',{numeric:true}))) {
      $(selector).add(new Option(field==='bits' ? value+'-bit' : value.replace('_',' '), value));
    }
  }
  for (const id of ['baseline','against','cohortBatch','cohortBits','cohortDefect']) {
    $('#'+id).onchange = () => {
      if ($('#baseline').value===$('#against').value) {
        const other = id==='baseline' ? '#against' : '#baseline';
        $(other).value = identifiers().find(k=>k!==$('#'+id).value);
      }
      renderDashboard();
    };
  }
  $('#swap').onclick = () => {
    const ref = $('#baseline').value;
    $('#baseline').value = $('#against').value;
    $('#against').value = ref;
    renderDashboard();
  };
  document.addEventListener('keydown',e=>{
    if (e.key==='Escape' && !$('#dashboard').hidden) dashboard(false);
  });
}

function dashboard(open) {
  if (open) previousScroll = window.scrollY;
  $('.shell').hidden = open;
  $('#dashboard').hidden = !open;
  $('#showMethods').lastChild.textContent = open ? 'Viewer' : 'Methods';
  if (open) {
    renderDashboard();
    $('#dashHeading').focus({preventScroll:true});
  } else {
    $('#showMethods').focus({preventScroll:true});
    reveal();
  }
  window.scrollTo(0, open ? 0 : previousScroll);
}

function inspectFromTable(id,key) {
  const sameCase = current?.id===id;
  if ((!sameCase || key!==method) && !canLeave()) return;
  if (!sameCase || key!==method) dirty = false;
  $('#find').value = '';
  $('#filter').value = 'all';
  previousScroll = 0;
  dashboard(false);
  useMethod(key);
  if (!sameCase) openCase(id);
  else { listCases(); reveal(); }
}

function renderDashboard() {
  const ref = $('#baseline').value, alt = $('#against').value;
  const batch = $('#cohortBatch').value, depth = $('#cohortBits').value;
  const defect = $('#cohortDefect').value;
  const hasDefect = c => c.rows.some(r=>r.defect_px>0);
  const items = catalog.runs[ref].filter(c=>
    (!defect || hasDefect(c)===(defect==='yes')) &&
    (!batch || c.rows[0].batch===batch) && (!depth || String(c.rows[0].bits)===depth));
  const deep = items.filter(c=>Number(c.rows[0].bits)===16).length;
  $('#depthNotice').hidden = !deep;
  $('#depthNotice').textContent = deep
    ? deep+' of '+items.length+' selected images are 16-bit. Check these rankings manually against the SEM.'
    : '';
  const counts = {};
  const chart = $('#methodBars');
  chart.replaceChildren();
  $('#barHeading').textContent = 'Agreement with '+methodInfo(ref).name;
  for (const key of identifiers()) {
    const n = counts[key] = {same:0, change:0, tie:0, missing:0};
    for (const a of items) n[result(a,byMethod.get(key).get(a.id))]++;
    const line = button('',()=>{
      if (key===ref) return;
      $('#against').value = key;
      renderDashboard();
    });
    line.setAttribute('aria-pressed',key===alt);
    line.disabled = key===ref;
    const label = document.createElement('span');
    label.textContent = methodInfo(key).name;
    const bar = document.createElement('span');
    bar.className = 'stack';
    const stats = document.createElement('span');
    const detail = [];
    for (const [kind,count] of Object.entries(n)) {
      const segment = document.createElement('i');
      segment.className = kind;
      segment.style.width = (items.length?100*count/items.length:0)+'%';
      bar.append(segment);
      if (kind==='missing' && count===0) continue;
      detail.push(outcomeNames[kind]+' '+count);
      const number = document.createElement('b');
      number.className = kind;
      number.textContent = count;
      stats.append(number);
    }
    line.title = detail.join(' · ');
    line.setAttribute('aria-label',label.textContent+' · '+line.title);
    line.append(label,bar,stats);
    chart.append(line);
  }
  const n = counts[alt];
  $('#cohortCount').textContent = items.length;
  $('#matchCount').textContent = n.same;
  $('#changeCount').textContent = n.change;
  $('#tieCount').textContent = n.tie;
  $('.barLegend .missing').hidden = $('#manualNotice').hidden = !n.missing;
  $('#manualNotice').textContent = n.missing+' cases have no lamella. These require manual review.';
  const groups = Object.keys(outcomeNames);
  const rows = items.map(a=>{
    const b = byMethod.get(alt).get(a.id);
    return {image_id:a.id,batch:a.rows[0].batch,bits:a.rows[0].bits,any_candidate_class3:hasDefect(a),
      reference:ref,reference_leaders:leaders(a),reference_gap:a.gap,reference_relative_gap:relativeGap(a),
      compared:alt,compared_leaders:leaders(b),compared_gap:b.gap,compared_relative_gap:relativeGap(b),outcome:result(a,b),
      mean_disagreement:a.mean,run_id:catalog.run_id,experiment_id:catalog.experiment.experiment_id};
  }).sort((a,b)=>groups.indexOf(a.outcome)-groups.indexOf(b.outcome));
  $('#refColumn').textContent = methodInfo(ref).name;
  $('#otherColumn').textContent = methodInfo(alt).name;
  $('#axes').textContent = 'Rows · '+methodInfo(ref).name+'   /   Columns · '+methodInfo(alt).name;
  $('#pairN').textContent = (n.same+n.change)+' pairs';
  const matrix = $('#matrix');
  matrix.replaceChildren();
  const filter = $('#outcome');
  filter.querySelector('option[value=pair]')?.remove();
  const show = selectedRows => {
    const body = $('#caseRows');
    body.replaceChildren();
    $('#caseTotal').textContent = 'Cases · '+selectedRows.length;
    $('#emptyResults').hidden = selectedRows.length>0;
    $('#exportComparison').disabled = !selectedRows.length;
    $('#exportComparison').onclick = () => download('comparison-'+ref+'-'+alt,selectedRows);
    for (const r of selectedRows) {
      const tr = body.insertRow();
      for (const v of [r.image_id,r.batch,r.reference_leaders]) tr.insertCell().textContent = v;
      gapCell(tr.insertCell(),r.reference_gap,r.reference_relative_gap);
      tr.insertCell().textContent = r.compared_leaders;
      gapCell(tr.insertCell(),r.compared_gap,r.compared_relative_gap);
      const cell = tr.insertCell();
      cell.className = r.outcome;
      cell.textContent = outcomeNames[r.outcome];
      tr.insertCell().append(button('Inspect →',()=>inspectFromTable(r.image_id,alt)));
    }
  };
  filter.onchange = () => {
    matrix.querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed','false');
    filter.querySelector('option[value=pair]')?.remove();
    show(rows.filter(r=>filter.value==='all' || filter.value===r.outcome));
  };
  filter.onchange();
  const axis = text => {
    const s = document.createElement('strong');
    s.textContent = text;
    matrix.append(s);
  };
  axis('');
  slots.forEach(axis);
  for (const a of slots) {
    axis(a);
    for (const b of slots) {
      const matches = rows.filter(r=>r.reference_leaders===a && r.compared_leaders===b);
      const cell = button(String(matches.length),()=>{
        filter.querySelector('option[value=pair]')?.remove();
        filter.add(new Option('Pair '+a+' → '+b,'pair'));
        filter.value = 'pair';
        matrix.querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed','false');
        cell.setAttribute('aria-pressed','true');
        show(matches);
        $('.caseTable').scrollIntoView({block:'nearest'});
      });
      cell.disabled = matches.length===0;
      cell.setAttribute('aria-label',a+' to '+b+', '+matches.length+' cases');
      cell.className = a===b?'same':'change';
      cell.style.setProperty('--intensity',Math.round(8+60*Math.sqrt(matches.length/(items.length||1)))+'%');
      matrix.append(cell);
    }
  }
}
