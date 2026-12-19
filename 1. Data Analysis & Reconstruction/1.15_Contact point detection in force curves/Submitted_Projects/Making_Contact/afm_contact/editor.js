// Author: William W. Hyatt II

const paged = scan.pages.length > 0;
const blocks = paged ? scan.pages : [{count:records.length, flagged:records.filter(r=>r.review).length}];
const total = blocks.reduce((n,b)=>n+b.count,0);
const required = blocks.reduce((n,b)=>n+b.flagged,0);
const decisions = new Map();
const done = blocks.map(()=>0);
let blockIndex = 0, dataFile, changed = false;
// Use the saved contact point if the curve has already been reviewed.
const currentPoint = () => decisions.get(row.trace_id) ?? row[row.method];

// Check that the selected sample is a whole number between 1 and 306.
function draftPoint() {
  const n = el("candidate").valueAsNumber;
  return Number.isInteger(n) && n>=1 && n<=306 ? n : null;
}
// Check whether the current edit still needs to be saved.
const isDirty = () => !!row && draftPoint() !== currentPoint();
// Count the flagged curves that still need to be reviewed.
const remaining = () => required-done.reduce((a,b)=>a+b,0);
// Check whether this curve still needs a decision.
const unresolved = r => r.review && !decisions.has(r.trace_id);
// List flagged curves first, starting with the largest gaps between models.
const byPriority = (a,b) => Number(b.review)-Number(a.review) || b.gap_samples-a.gap_samples;

// Show or clear a message in the viewer.
function message(text="") {
  el("message").textContent = text;
  el("message").hidden = !text;
}

// Pause editing while the viewer loads or exports data.
async function task(action) {
  if (el("session").disabled || isDirty()) return;
  message();
  el("session").disabled = el("openScan").disabled = true;
  try { await action(); }
  catch (e) { message(e.message || "Could not complete that operation."); }
  finally {
    el("activity").textContent = "";
    el("session").disabled = el("openScan").disabled = false;
    el("page").selectedIndex = blockIndex;
  }
}

// Update the review count and enable export once all flagged curves are reviewed.
function updateProgress() {
  const left = remaining(), dirty = isDirty();
  el("progressLabel").textContent = required ? (required-left).toLocaleString()+" of "+required.toLocaleString()
    +" flagged curves reviewed" : "No curves require review";
  el("progress").max = required || 1;
  el("progress").value = required ? required-left : 1;
  el("tip").textContent = dirty ? "Save or cancel the current edit before moving on."
    : left ? left.toLocaleString()+" still pending. Confirm or correct each flagged contact to unlock the final CSV."
    : "Ready to export all "+total.toLocaleString()+" predictions with final contact positions.";
  el("export").disabled = dirty || left !== 0;
  el("pending").disabled = dirty || left === 0;
  el("save").disabled = dirty;
  el("resume").disabled = dirty;
  for (const id of ["page","go","jump","trace"]) el(id).disabled = dirty;
  el("only").disabled = dirty || !flagged.length;
  el("prev").disabled = dirty || picker.selectedIndex <= 0;
  el("next").disabled = dirty || picker.selectedIndex === list.length-1;
}

// Label each curve with its trace ID, review status and model agreement.
function optionText(r) {
  const p = decisions.get(r.trace_id);
  const status = p ? (p === r[r.method] ? "Confirmed" : "Corrected to "+p) : (r.review ? "Pending" : "Automatic");
  return "Curve "+r.curve_id+"  ·  Trace "+r.trace_id+"  ·  "+status+"  ·  Gap "+r.gap_samples
    +(strict ? "  ·  Width "+r.xgb_width : "");
}

// List all curves in the current block or just the flagged ones.
function showList(target=row) {
  list = el("only").checked ? flagged : records;
  const choices = document.createDocumentFragment();
  for (const r of list) choices.append(new Option(optionText(r),String(r.trace_id)));
  picker.replaceChildren(choices);
  showCurve(Math.max(0,list.indexOf(target)));
}

// Show the force and displacement at the selected contact point.
function updateEditor() {
  const sample = draftPoint(), dirty = isDirty(), saved = decisions.has(row.trace_id);
  const original = row[row.method], state = el("editorState");
  state.textContent = dirty ? "Unsaved edit" : saved ? (sample === original ? "Confirmed" : "Corrected")
    : row.review ? "Pending review" : "Automatic";
  state.classList.toggle("pending",!dirty && !saved && row.review);
  state.classList.toggle("editing",dirty);
  el("commit").disabled = !sample || !dirty;
  el("commit").textContent = dirty && sample === original ? "Restore prediction" : "Save correction";
  el("confirm").disabled = dirty || !row.review || saved;
  el("reset").disabled = !dirty && !saved;
  el("reset").textContent = dirty ? "Cancel edit" : "Undo";
  const info = el("editorText");
  if (!sample) info.textContent = "Enter a whole sample number between 1 and 306.";
  else {
    const delta = sample-original;
    const label = dirty ? "Preview" : unresolved(row) ? "Prediction" : "Final contact";
    info.textContent = label+" "+sample+"  ·  "+metric(row.force[sample-1])+" nN"
      +(row.x ? "  ·  "+metric(row.x[sample-1])+" nm" : "")
      +(delta ? "  ·  "+(delta>0?"+":"")+delta+" from prediction "+original : "");
  }
  updateProgress();
}

// Show the proposed contact point on the curve before saving it.
function preview(n) {
  message();
  if (n !== undefined) el("candidate").value=n;
  updateEditor();
  draw();
}

// Save or undo the decision for this trace and update the review count.
function decide(sample) {
  if (sample === null || !row.review && sample === row[row.method]) decisions.delete(row.trace_id);
  else decisions.set(row.trace_id,sample);
  changed = true;
  message();
  done[blockIndex] = flagged.filter(r=>!unresolved(r)).length;
  picker.selectedOptions[0].textContent = optionText(row);
  showCurve(picker.selectedIndex);
  if (sample !== null && el("advance").checked && remaining()) el("pending").click();
}
el("candidate").oninput = () => preview();

// Use Enter to save the contact point and Escape to cancel the edit.
el("candidate").onkeydown = event => {
  if (event.key==="Enter") {
    event.preventDefault();
    if (event.repeat) return;
    if (!el("commit").disabled) el("commit").click();
    else if (!el("confirm").disabled) el("confirm").click();
  }
  if (event.key==="Escape" && isDirty()) preview(currentPoint());
};
el("reset").onclick = () => isDirty() ? preview(currentPoint()) : decide(null);
el("confirm").onclick = () => decide(row[row.method]);
el("commit").onclick = () => { if (draftPoint()) decide(draftPoint()); };
el("only").onchange = () => showList();
el("prev").onclick = () => showCurve(picker.selectedIndex-1);
el("next").onclick = () => showCurve(picker.selectedIndex+1);
picker.onchange = () => showCurve(picker.selectedIndex);

// Check that this block belongs to the scan before reading its curves.
async function readBlock(i) {
  if (!paged) return records;
  if (i===blockIndex && records.length) return records;
  const b = blocks[i], blob = dataFile.slice(b.offset,b.offset+b.size);
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256",await blob.arrayBuffer()));
  if (Array.from(hash,x=>x.toString(16).padStart(2,"0")).join("") !== b.sha256)
    throw Error("Scan data does not match this report. Choose the original .afmdata file.");
  const rows = await new Response(blob.stream().pipeThrough(new DecompressionStream("gzip"))).json();
  if (rows.length !== b.count || rows.filter(r=>r.review).length !== b.flagged)
    throw Error("Incomplete scan data. Recreate the report.");
  return rows.sort(byPriority);
}

// Show the selected group of curves and the criteria used to flag them.
function displayBlock(i,rows,target) {
  blockIndex=i;
  records=rows;
  flagged=records.filter(r=>r.review);
  strict=records[0].review_policy==="strict";
  el("page").selectedIndex=i;
  if (!flagged.length || target && !target.review) el("only").checked=false;
  el("policy").textContent = strict ? "Strict review" : "Standard review";
  el("width-row").hidden = !strict;
  el("threshold").textContent = strict
    ? "A gap or width above 10 samples triggers review. Width spans the 0.1 and 0.9 XGBoost score positions."
    : "A gap above 10 samples between XGBoost and the pretrained U-Net flags a curve for review.";
  el("session").hidden=false;
  el("attach").hidden=true;
  showList(target || records[0]);
}
el("page").onchange = () => task(async () => {
  const index = el("page").selectedIndex;
  displayBlock(index,await readBlock(index));
});

// Find the next flagged curve, even if it is in another block.
el("pending").onclick = () => task(async () => {
  const index = records.indexOf(row);
  const next = records.slice(index+1).find(unresolved);
  if (next) return showCurve(list.indexOf(next));
  for (let n=1;n<=blocks.length;n++) {
    const i = (blockIndex+n)%blocks.length;
    if (done[i]===blocks[i].flagged) continue;
    const rows=await readBlock(i);
    return displayBlock(i,rows,rows.find(unresolved));
  }
});

// Jump to a curve using its trace ID.
el("go").onclick = () => task(async () => {
  const id=el("jump").valueAsNumber;
  let i = paged ? Math.floor((id-1)/blocks[0].count) : 0;
  if (!Number.isSafeInteger(id) || id<1 || i>=blocks.length) throw Error("Enter a trace ID from this report.");
  const rows=await readBlock(i), target=rows.find(r=>r.trace_id===id);
  if (!target) throw Error("Trace ID not found in this report.");
  displayBlock(i,rows,target);
  el("jump").value="";
});
el("jump").onkeydown = e => { if(e.key==="Enter") el("go").click(); };

// Open the curves in the report or ask for the matching scan file.
function start() {
  el("status").textContent = total.toLocaleString()+" curves  ·  "+(total-required).toLocaleString()
      +" automatic  ·  "+required.toLocaleString()+" flagged";
  el("find").hidden = total<=15;
  if (!paged) return displayBlock(0,records);
  el("page").hidden=false;
  el("attach").hidden=false;
  el("companion").textContent=scan.filename;
  const choices=document.createDocumentFragment();
  blocks.forEach((b,i)=>choices.append(new Option("Block "+(i+1)+" / "+blocks.length+" · "+b.flagged+" flagged",i)));
  el("page").append(choices);

  // Check the selected scan file before opening the first block.
  el("openScan").onchange = e => task(async () => {
    dataFile=e.target.files[0];
    e.target.value="";
    if (!dataFile) return;
    if (!globalThis.DecompressionStream || !globalThis.crypto?.subtle)
      throw Error("Use a current browser with local gzip and SHA-256 support.");
    const last=blocks[blocks.length-1];
    if (dataFile.size!==last.offset+last.size) throw Error("Select the matching .afmdata file from the same run.");
    displayBlock(0,await readBlock(0));
  });
}

// Download the review progress or final CSV to this computer.
function download(blob,filename) {
  const a=document.createElement("a");
  a.href=URL.createObjectURL(blob);
  a.download=filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(()=>URL.revokeObjectURL(a.href),60000);
}

// Save the decisions so we can finish reviewing the scan later.
el("save").onclick = () => {
  const json=JSON.stringify({version:1,report:scan.id,decisions:[...decisions]});
  download(new Blob([json],{type:"application/json"}),"contact_review_"+scan.id.slice(0,8)+".json");
  changed=false;
};
el("resume").onclick = () => el("openDraft").click();

// Check that the saved decisions match this scan before restoring them.
el("openDraft").onchange = e => task(async () => {
  const file=e.target.files[0];
  e.target.value="";
  if (!file) return;
  let draft;
  try { draft=JSON.parse(await file.text()); } catch { throw Error("Choose a saved review JSON file."); }
  if (draft?.version!==1 || draft.report!==scan.id || !Array.isArray(draft.decisions))
    throw Error("This saved review belongs to a different report or version.");
  const incoming=new Map();
  for (const pair of draft.decisions) {
    if (!Array.isArray(pair) || pair.length!==2 || !Number.isSafeInteger(pair[0])
        || !Number.isInteger(pair[1]) || pair[1]<1 || pair[1]>306 || incoming.has(pair[0]))
      throw Error("Invalid or duplicate review decision. Current decisions were preserved.");
    incoming.set(pair[0],pair[1]);
  }
  let matched=0;
  const counts=[];
  for (let i=0;i<blocks.length;i++) {
    el("activity").textContent="Checking saved review · Block "+(i+1)+" of "+blocks.length;
    const rows=await readBlock(i);
    counts.push(rows.filter(r=>r.review && incoming.has(r.trace_id)).length);
    for (const r of rows) if (incoming.has(r.trace_id)) matched++;
  }
  if (matched!==incoming.size) throw Error("The saved review contains an unknown trace.");
  if (changed && !confirm("Replace your unsaved decisions with this saved review?")) return;
  decisions.clear();
  for (const [id,p] of incoming) decisions.set(id,p);
  counts.forEach((n,i)=>done[i]=n);
  changed=false;
  const i=blocks.findIndex((b,j)=>b.flagged>done[j]);
  const rows=await readBlock(i<0 ? blockIndex : i);
  displayBlock(i<0 ? blockIndex : i,rows,rows.find(unresolved));
});

// Quote values that contain commas, line breaks or quotation marks.
function csvField(value) {
  const s=String(value ?? "");
  return /[",\r\n]/.test(s) ? '"'+s.replaceAll('"','""')+'"' : s;
}
// Combine the values for one curve into a CSV row.
const csvLine = cells => cells.map(csvField).join(",")+"\r\n";

// Combine reviewed and automatically accepted contact points in the original trace order.
el("export").onclick = () => task(async () => {
  if (remaining()!==0) throw Error("Review every flagged curve before exporting.");
  const parts=[];
  let columns, count=0;
  for (let i=0;i<blocks.length;i++) {
    el("activity").textContent="Building CSV · Block "+(i+1)+" of "+blocks.length;
    const rows=[...await readBlock(i)].sort((a,b)=>a.trace_id-b.trace_id);
    const lines=[];
    for (const r of rows) {
      if (unresolved(r)) throw Error("A flagged contact still needs review.");
      if (paged && r.trace_id!==count+1) throw Error("Unexpected trace order in the data file.");
      const original=r.prediction;
      if (!columns) {
        columns=Object.keys(original);
        lines.push(csvLine([...columns,"review_status","final_point","final_x_nm","final_force_nN"]));
      }
      const point=decisions.get(r.trace_id) ?? r[r.method];
      const edited=point!==r[r.method];
      const status=edited ? "corrected" : decisions.has(r.trace_id) ? "confirmed" : "automatic";
      const position=edited ? r.x?.[point-1] : original.predicted_x_nm;
      const force=edited ? r.force[point-1] : original.predicted_force_nN;
      lines.push(csvLine([...columns.map(k=>original[k]),status,point,position,force]));
      count++;
    }
    parts.push(new Blob(lines));
  }
  if (count!==total) throw Error("Incomplete scan. No CSV was exported.");
  download(new Blob(parts,{type:"text/csv;charset=utf-8"}),"contacts_final.csv");
  changed=false;
});

// Warn the reviewer before closing a report with unsaved changes.
window.addEventListener("beforeunload",event=>{
  if (changed || isDirty()) {
    event.preventDefault();
    event.returnValue=true;
  }
});
