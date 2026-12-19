"use strict";
const replay=DATA.replay, checkpoints=DATA.study.groups.fixed.curve;
const ibmScale=[[0,"#111429"],[.17,"#343375"],[.33,"#785ef0"],[.51,"#dc267f"],
                [.7,"#fe6100"],[.88,"#ffb000"],[1,"#fff3cf"]];
const diverging=[[0,"#b5dcff"],[.20,"#648fff"],[.36,"#6149bc"],[.5,"#17172d"],
                 [.64,"#a01d60"],[.8,"#fe6100"],[1,"#ffcf66"]];
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const signed=v=>(v>0?"+":"")+(v && Math.abs(v)<.01?v.toPrecision(2):v.toFixed(2)).replace("-","−");
const percent=v=>(100*v).toFixed(1)+"%";
const formatCI=(a,formatter)=>a.map(v=>formatter(v)).join(" to ");
const side=replay.axis.length, pixels=side*side;
let codes;

async function prepareReplay() {
  const f=replay.fields, bytes=await inflate(f.binary);
  const count=(2+3*checkpoints.length*replay.seeds.length)*replay.heights.length*pixels;
  if(bytes.length!==2*count) throw Error("The replay stack is incomplete.");
  delete f.binary;
  codes=new Uint16Array(count);
  // Undo byte shuffle and the two first differences, wrapping modulo 2^16.
  for(let i=0;i<count;i++) {
    const delta=bytes[i]+256*bytes[count+i];
    codes[i]=delta+(i%pixels>=side?codes[i-side]:0);
  }
  for(let i=0;i<count;i++) if(i%side) codes[i]+=codes[i-1];
}
function plane(channel,height) {
  const i=channel*replay.heights.length+height, f=replay.fields;
  return Array.from(codes.subarray(i*pixels,(i+1)*pixels),v=>v*f.step[i]+f.offset[i]);
}
function resetReplay() {
  $("elapsed").value=checkpoints.findIndex(p=>p.seconds===15);
  $("quantity").value="contrast"; $("plane").value="0"; $("seed").selectedIndex=0;
  $("radius").value="3"; $("sites").checked=$("rois").checked=true;
}
function bindReplay() {
  for(const v of replay.seeds) $("seed").add(new Option(v,v));
  for(const v of replay.heights) $("plane").add(new Option(v+" Å",v));
  for(const v of replay.radii) $("radius").add(new Option(v+" Å",v));
  $("elapsed").max=checkpoints.length-1;
  resetReplay();
  const q=new URLSearchParams(location.search);
  for(const [key,id] of [["z","plane"],["map","quantity"],["seed","seed"],["radius","radius"]]) {
    if(Array.from($(id).options).some(o=>o.value===q.get(key))) $(id).value=q.get(key);
  }
  const step=checkpoints.findIndex(p=>p.seconds===Number(q.get("seconds")));
  if(step>=0) $("elapsed").value=step;
  for(const id of ["sites","rois","elapsed"]) $(id).oninput=()=>{stop();render();};
  $("runReplay").onclick=()=>{
    if(timer){stop();return;}
    $("elapsed").value=0; render();
    $("runReplay").textContent="Ⅱ"; $("runReplay").setAttribute("aria-label","Pause scan replay");
    timer=setInterval(()=>{
      $("elapsed").stepUp();
      if(+$("elapsed").value===checkpoints.length-1) stop();
      render();
    },1150);
  };
  for(const button of document.querySelectorAll("[data-go],[data-mode]")) button.onclick=()=>{
    if(button.dataset.mode) $("quantity").value=button.dataset.mode;
    navigate(button.dataset.go || "replay");
    document.querySelector("nav").scrollIntoView({block:"start"});
  };
}
function syncLocation() {
  // The hosted explorer is shareable. No navigation or history edits needed offline.
  if(!/^https?:$/.test(location.protocol)) return;
  const url=new URL(location.href);
  url.search=new URLSearchParams({view:page});
  if(page==="decision"){
    url.searchParams.set("seconds",5*(1+Number($("decisionStep").value)));
    url.searchParams.set("region",$("decisionRegion").value);
  }
  for(const [key,id] of Object.entries(evidenceParams[page]||{})) url.searchParams.set(key,$(id).value);
  if(page==="feedback" && $("planZoom").checked) url.searchParams.set("zoom","1");
  if(page==="replay"){
    const q=url.searchParams;
    q.set("map",$("quantity").value); q.set("seconds",checkpoints[+$("elapsed").value].seconds);
    q.set("z",$("plane").value); q.set("seed",$("seed").value);
    if($("radius").value!=="3") q.set("radius",$("radius").value);
  }
  if(url.href!==location.href) history.replaceState(null,"",url);
}

function lateralForce(u) {
  // Centered differences inside the grid, one-sided at edges. 1 meV / Å = 1.602176634 pN.
  const dx=replay.axis[1]-replay.axis[0];
  return u.map((_,i)=>{
    const slope=(j,d)=>{
      const a=j>0?1:0,b=j<side-1?1:0;
      return (u[i+b*d]-u[i-a*d])/((a+b)*dx);
    };
    return 1.602176634*Math.hypot(slope(i%side,1),slope(Math.floor(i/side),side));
  });
}
function regionOutlines(radius) {
  if(!$("rois").checked) return [];
  const shape=(type,x0,y0,x1,y1)=>({type,x0,y0,x1,y1,line:{width:1.5,color:"#f8faff",dash:"dot"}});
  const shapes=[1,radius].map(r=>shape("circle",9.95-r,9.95-r,9.95+r,9.95+r));
  for(const a of [.35,17.45]) for(const b of [.35,17.45]) shapes.push(shape("rect",a,b,a+2.1,b+2.1));
  return shapes;
}
function displayRange(fields,centered=false,positive=false) {
  const lo=Math.min(...fields.map(v=>Math.min(...v))),hi=Math.max(...fields.map(v=>Math.max(...v)));
  if(centered) {
    const lim=Math.max(Math.abs(lo),Math.abs(hi),.001);
    return [-lim,lim,diverging];
  }
  return [positive?0:lo,Math.max(hi,lo+.001),ibmScale];
}
function replayMap(i,title,desc,field,unit,range,shapes,sites=[]) {
  $("name"+i).textContent=title; $("desc"+i).textContent=desc;
  const [zmin,zmax,colorscale]=range, values=replay.axis.map((_,j)=>field.slice(j*side,(j+1)*side));
  const traces=[{type:"heatmap",z:values,x:replay.axis,y:replay.axis,colorscale,zmin,zmax,showscale:false,
    hovertemplate:"x %{x:.1f} Å · y %{y:.1f} Å<br>"+title+" · %{z:.3f} "+unit+"<extra></extra>"}];
  if(sites.length && $("sites").checked) {
    traces.push({type:"scatter",mode:"markers",x:sites.map(s=>s[0]),y:sites.map(s=>s[1]),
      marker:{size:5.6,color:"#0d1117",line:{width:1.25,color:"#fff"}},customdata:sites,
      hovertemplate:"Reading #%{customdata[4]} · %{customdata[3]} ms<br>x %{x:.2f} Å · y %{y:.2f} Å"+
        "<br>Drive %{customdata[5]:.4f} Hz<br>Phase %{customdata[6]:.3f} mrad<extra></extra>"});
  }
  const axes=xyAxes("x (Å)","y (Å)");
  for(const a of Object.values(axes)) {
    Object.assign(a,{range:[.25,19.65],constrain:"domain",tickvals:[1,5,10,15,19],showgrid:false});
    a.title.standoff=1;
  }
  axes.yaxis.scaleanchor="x";
  plot("fieldMap"+i,traces,{...axes,margin:{l:38,r:13,t:10,b:36},shapes,hoverdistance:6});
  const scale=$("scale"+i), bar=document.createElement("i");
  bar.style.background="linear-gradient(to right,"+colorscale.map(([v,c])=>c+" "+100*v+"%").join(",")+")";
  scale.replaceChildren(fmt(zmin,4),bar,fmt(zmax,4)+" "+unit);
}
function drawComparison(i,col,t,h,s) {
  const vals=replay.deltas[t].map(g=>g[h][col]), ref=replay.reference[h][col];
  const count=vals.filter(v=>v*ref>0).length;
  $("sign"+i).textContent=count+"/"+vals.length+" signs agree";
  $("sign"+i).className=count===vals.length?"blue":"amber";
  $("value"+i).innerHTML="<b class='blue'>"+signed(mean(vals))+"</b> meV mean &nbsp; vs &nbsp; "+
      "<b class='amber'>"+signed(ref)+"</b> meV dense";
  const all=replay.deltas.flatMap(step=>step.map(g=>g[h][col])).concat(ref,0);
  const a=Math.min(...all),b=Math.max(...all),pad=.08*(b-a);
  const runs={type:"scatter",mode:"markers",x:vals,y:[.41,.27,.69,.55,.82,.14],customdata:replay.seeds,
    marker:{size:vals.map((_,j)=>j===s?12:8),color:vals.map((_,j)=>j===s?"#abc5ff":"#648fff"),
      line:{width:vals.map((_,j)=>j===s?2:0),color:"#fff"}},
    hovertemplate:"Seed %{customdata} · %{x:+.3f} meV<extra></extra>"};
  const dense={type:"scatter",mode:"markers",x:[ref],y:[.5],marker:{symbol:"diamond",color:copper,size:12},
    hovertemplate:"Dense inversion · %{x:+.3f} meV<extra></extra>"};
  plot("spark"+i,[runs,dense],{dragmode:false,margin:{l:15,r:15,t:4,b:26},
    xaxis:{...axis,range:[a-pad,b+pad],nticks:7,zeroline:true,zerolinecolor:"#c5cfda"},
    yaxis:{visible:false,range:[-.04,1]},shapes:[guide(ref,copper)]},
    pt=>{if(pt.curveNumber===0){$("seed").value=pt.customdata;render();}});
  return count;
}
function drawReplay() {
  const mode=$("quantity").value, t=+$("elapsed").value, p=checkpoints[t];
  const z=+$("plane").value, h=replay.heights.indexOf(z), s=replay.seeds.indexOf(+$("seed").value);
  const radius=+$("radius").value, base=2+3*(t*replay.seeds.length+s), run=replay.scores[t][s];
  const sites=replay.points.slice(0,p.n).flatMap((r,j)=>r[2]===z?[[...r,j+1,...replay.observed[s][j]]]:[]);
  const desc="Seed "+replay.seeds[s]+" · "+(sites.length?sites.length+" readings at "+z+" Å":"no readings at "+z+" Å");
  const shapes=regionOutlines(radius);
  $("budget").textContent=p.seconds+" s"; $("reads").textContent=p.n+" readings";
  $("elapsed").setAttribute("aria-valuetext",p.seconds+" seconds; "+p.n+" readings");
  $("title").textContent="What can "+p.n+" readings resolve?";
  const col=1+replay.radii.indexOf(radius);
  const corner=drawComparison(0,0,t,h,s), ring=drawComparison(1,col,t,h,s);
  const n=replay.seeds.length;
  $("subtitle").textContent="In "+p.seconds+" simulated seconds, "+p.successes+"/"+n+
    " fixed scans met both map targets. At "+z+" Å, "+corner+"/"+n+
    " got the center–corner ordering right and "+ring+"/"+n+" got the center–ring ordering right.";
  const order=v=>v<0?"below":v>0?"above":"level with";
  $("verdict").textContent="Seed "+replay.seeds[s]+" puts the center "+order(replay.deltas[t][s][h][col])+
    " the "+radius+" Å ring in energy. The dense reference puts it "+order(replay.reference[h][col])+" the ring.";
  let ref=plane(0,h), est=plane(base,h);
  let score="Near-surface contrast RMSE · "+p.near_contrast.toFixed(2)+" meV (six-run mean)", explanation;
  if(mode==="split") {
    const outside=v=>Math.abs(v-9.95)>=7.5;
    const bulk=mean(est.filter((_,i)=>outside(replay.axis[i%side])&&outside(replay.axis[Math.floor(i/side)])));
    const apex=est.map(u=>u-bulk),range=displayRange([est]);
    replayMap(0,"Fixed scan · total",desc,est,"meV",range,shapes,sites);
    replayMap(1,"Bulk proxy","Corner mean · "+bulk.toFixed(2)+" meV",est.map(()=>bulk),"meV",range,shapes);
    replayMap(2,"Apex proxy","Total minus the uniform bulk proxy",apex,"meV",displayRange([apex],true),shapes);
    explanation="A uniform background is assumed, not measured. Any real lateral bulk variation enters the apex proxy.";
    score="Total = bulk + apex";
  } else if(mode==="uncertainty") {
    const sd=plane(base+2,h),err=est.map((v,j)=>v-ref[j]),abs=err.map(Math.abs),half=sd.map(v=>1.95996398454*v);
    const rel=err.map((v,j)=>v/sd[j]),range=displayRange([abs,half],false,true);
    replayMap(0,"Absolute error","Distance from dense U",abs,"meV",range,shapes);
    replayMap(1,"95% half-width",desc,half,"meV",range,shapes,sites);
    replayMap(2,"Standardized error","Outside the interval if |error / SD| > 1.96",rel,"SD",displayRange([rel],true),shapes);
    explanation="Pointwise intervals for total energy, not for the apex, the bulk or their regional differences.";
    score="This plane · "+percent(run.coverage[h])+" covered · "+run.width[h].toFixed(2)+" meV mean full width";
  } else {
    const force=mode==="vertical" || mode==="lateral",unit=force?"pN":"meV";
    if(mode==="contrast") {
      const r=mean(ref),e=mean(est);
      ref=ref.map(v=>v-r); est=est.map(v=>v-e);
    } else if(mode==="vertical") {
      ref=plane(1,h); est=plane(base+1,h);
    } else if(mode==="lateral") {
      ref=lateralForce(ref); est=lateralForce(est);
    }
    const err=est.map((v,j)=>v-ref[j]),range=displayRange([ref,est],mode==="contrast",mode==="lateral");
    replayMap(0,"Dense reference","3,001 heights · evaluation only",ref,unit,range,shapes);
    replayMap(1,"Fixed scan",desc,est,unit,range,shapes,sites);
    replayMap(2,"Signed error","Fixed scan minus dense reference",err,unit,displayRange([err],true),shapes);
    explanation={contrast:"Energy relative to each plane’s mean. Blue is lower, orange is higher.",
      energy:"Interaction energy relative to infinite separation, assuming zero shift beyond 30 Å.",
      vertical:"Negative normal force points toward the sample. Derived by inversion, not directly measured.",
      lateral:"Magnitude of the in-plane energy gradient. Differentiation amplifies noise."}[mode];
    if(force) score="This plane · "+Math.sqrt(mean(err.map(v=>v*v))).toFixed(2)+" pN RMSE";
    if(mode==="energy") score="Pooled total RMSE · "+p.total.toFixed(2)+" meV (six-run mean)";
  }
  $("explain").textContent=explanation; $("score").textContent=score;
}
function guide(x,color,dash="dot") {
  return {type:"line",x0:x,x1:x,y0:0,y1:1,yref:"paper",layer:"below",line:{color,dash,width:1.6}};
}

const policyNames={fixed:"Fixed",sobol:"Sobol",targeted:"Geometric",active:"Active"};
const policyColors={fixed:"#648fff",sobol:"#baabff",targeted:"#ff92c7",active:"#ff8540"};
function resultTable(headers,rows) {
  const table=document.createElement("table");
  for(const [i,row] of [headers,...rows].entries()){
    const tr=table.insertRow();
    for(const [j,value] of row.entries()){
      const cell=document.createElement(!i || !j?"th":"td");
      if(!i || !j) cell.scope=i?"row":"col";
      cell.textContent=value; tr.append(cell);
    }
  }
  return table;
}
function decisionPlot(id,rows,ref,gap) {
  const series=[], values=[ref];
  for(const [i,row] of rows.entries()){
    const {method,name,color,points,stats}=row;
    const v=points.map(p=>gap?p.delta:p.rmse),m=gap?stats.mean:mean(v);
    values.push(...v);
    series.push({type:"scatter",mode:"markers",name,x:v,y:v.map((_,j)=>i-.27+.54*j/(v.length-1)),
      customdata:points.map(p=>p.seed),marker:{color,opacity:.8,size:7},
      hovertemplate:name+" · seed %{customdata}<br>%{x:.3f} meV<extra></extra>"});
    const avg={type:"scatter",mode:"markers",name:method,x:[m],y:[i],
      marker:{symbol:"diamond",color,size:12,line:{color:"#fff",width:1.3}},
      hovertemplate:name+" · mean %{x:.3f} meV<extra></extra>"};
    if(gap) {
      const [lo,hi]=stats.mean_ci95;
      avg.error_x={type:"data",array:[hi-m],symmetric:false,arrayminus:[m-lo],color:ink,width:5,thickness:1.6};
      avg.hovertemplate=name+" · mean %{x:.3f} meV<br>95% CI "+formatCI([lo,hi],v=>v.toFixed(2))+"<extra></extra>";
    }
    series.push(avg);
  }
  const axes=xyAxes(gap?"Center minus comparison region (meV)":"Contrast RMSE (meV)","");
  if(gap && $("decisionRegion").value!=="corners") values.push(0);
  const lo=Math.min(...values),hi=Math.max(...values),pad=(hi-lo)*.08;
  Object.assign(axes.xaxis,{range:[lo-pad,hi+pad],zeroline:gap,zerolinecolor:"#c5cfda",nticks:6});
  Object.assign(axes.yaxis,{range:[rows.length-.5,-.5],showgrid:false,tickvals:rows.map((_,j)=>j),
      ticktext:rows.map(r=>r.name),tickfont:{size:12},ticks:""});
  const label={x:ref,y:1.02,yref:"paper",text:gap?"Dense":"Limit",font:{color:copper,size:11},
    showarrow:false,yanchor:"bottom"};
  plot(id,series,{...axes,margin:{l:80,b:47,t:29,r:23},shapes:[guide(ref,copper,"dash")],annotations:[label]});
}
function drawDecision() {
  const d=DATA.study.decision,step=+$("decisionStep").value,region=$("decisionRegion").value;
  const seconds=d.trials[0].curve[step].seconds,ref=d.reference_meV[region],last=seconds===d.protocol.seconds;
  const rows=d.protocol.methods.map(method=>{
    const result=last?d.summary[method]:d.intermediate[method][seconds];
    const points=d.trials.filter(r=>r.method===method).map(r=>({
      seed:r.seed,delta:r.curve[step].gaps[region],rmse:r.curve[step].near_contrast}));
    return {method,name:policyNames[method],color:policyColors[method],result,stats:result[region],points};
  });
  $("referenceGap").textContent="Dense reference: "+signed(ref)+" meV · center is "+(ref<0?"lower":"higher");
  decisionPlot("gapPlot",rows,ref,true);
  decisionPlot("tradePlot",rows,DATA.study.targets.near_contrast,false);
  const table=resultTable(["Scan","Sign agrees","Exact 95% interval","Mean gap (meV)","Mean |error| (meV)",
    "Contrast RMSE (meV)","Map passes"],rows.map(({name,result,stats:g})=>[
      name,g.sign_correct+"/"+g.n,formatCI(g.exact_95,percent),signed(g.mean),g.mae.toFixed(2),
      result.near_contrast.toFixed(3),result.passed+"/"+g.n]));
  rows.forEach((row,i)=>table.rows[i+1].cells[0].style.color=row.color);
  $("policyComparison").replaceChildren(table);
  const fixed=rows.find(r=>r.method==="fixed"),active=rows.find(r=>r.method==="active"),n=active.stats.n;
  $("subtitle").textContent="At "+seconds+" s, the active scan got the regional ordering right in "+
    active.stats.sign_correct+"/"+n+" runs and passed the map test in "+active.result.passed+"/"+n+
    ". The fixed scan scored "+fixed.stats.sign_correct+"/"+n+" and "+fixed.result.passed+"/"+n+", respectively.";
  let message="Mean absolute gap error: "+fixed.stats.mae.toFixed(2)+" meV for fixed and "+
    active.stats.mae.toFixed(2)+" meV for active.";
  if(last) {
    const pair=d.paired.active[region];
    message+=" Paired change (active − fixed): "+signed(pair.mean)+
      " meV (95% CI "+formatCI(pair.mean_ci95,v=>signed(v))+").";
  }
  if(last && region==="ring") message+=" Both geometric and active scans recovered the sign, but neither passed the map test. At 10 s, active scored 10/12 versus 0/12 for the geometric pattern.";
  if(seconds===10 && region==="ring") message+=" At this secondary checkpoint, all three non-adaptive designs scored 0/12. The active and geometric designs had identical first batches.";
  $("decisionResult").textContent=message;
  drawReuse(seconds,region);
  if(DATA.study.balance) drawBalance(DATA.study.balance);
}
function drawBalance(balance) {
  $("balanceResult").hidden=false;
  const limit=+$("balanceLimit").value,{targets,flat}=DATA.study;
  const original=limit===targets.near_contrast;
  // Rescore each paired trial, not the average curve. Leave all frozen results intact.
  const a=balance.protocol.slots.map(k=>{
    const passing=balance.trials.filter(r=>r.slots===k && r.total<=targets.total &&
      r.near_contrast<=limit && r.near_contrast<flat);
    const joint=passing.filter(r=>r.gaps.ring*balance.reference_meV.ring>0).length;
    return {...balance.summary[k],passed:passing.length,joint};
  }),n=a[0].n;
  $("balanceQuestion").textContent="Separate test · "+n+" new paired seeds · 3 Å ring · 15 s. We redirected up to "+
    a.at(-1).local_reads+" of 300 readings toward the regional decision without changing the dwell times or heights.";
  const bars=[["Map pass","#648fff",r=>r.passed],["Sign agrees","#ffb000",r=>r.ring.sign_correct],
    ["Both","#dc267f",r=>r.joint]].map(([name,color,get])=>({
      type:"bar",name,x:a.map(r=>String(r.local_reads)),y:a.map(get),marker:{color},text:a.map(get),
      textposition:"outside",textfont:{size:12},cliponaxis:false,
      customdata:original?a.map(r=>formatCI(r.joint_exact_95,percent)):undefined,
      hovertemplate:"%{x} local readings · "+name+": %{y}/"+n+
        (original && name==="Both"?"<br>95% interval: %{customdata}":"")+"<extra></extra>"}));
  const axes=xyAxes("Readings reserved for regional sampling","Runs");
  Object.assign(axes.xaxis,{type:"category",showgrid:false});
  Object.assign(axes.yaxis,{range:[0,n+2.2],dtick:3});
  plot("balancePlot",bars,{...axes,barmode:"group",showlegend:true,legend:{...legend,y:1.19},
    margin:{l:52,t:55,r:14,b:49}});
  const example=a.find(r=>r.local_reads===36);
  $("balanceNote").textContent=(original?"Original test. ":"Exploratory only. ")+
    "At "+limit.toFixed(2)+" meV, "+example.joint+"/"+n+
    " runs with 36 reserved readings got the sign right and passed the map test together. "+
    (original?"Only one run with no reserved readings did both. Try 12.75 meV to see why the limit matters.":
    "Only this follow-up chart changes. These are the same scans, not a new validation or a new target.");
}

function drawPhysics() {
  drawGridCheck();
  const {robustness:r,mismatch:m}=DATA.study;
  const real=r.groups["real/noisy"].curve[0].models,synthetic=r.groups["structured/noisy"].curve[0].models;
  const headings=["Model","Total","Contrast","Passes"];
  const comparisons=[["cubic","Natural cubic"],["makima","Modified Akima"],["wang","Power-law tail"],["range","Varying bulk"]];
  const changes=[["nominal","Nominal"],["slower_z","Z settling: 30 ms"],["higher_q","Q = 4,500"],["slower_pll","PLL gain: 210 Hz/(rad·s)"]];
  const rows=(labels,data,n)=>labels.map(([k,label])=>{
    const row=data[k];return [label,row.total.toFixed(2),row.near_contrast.toFixed(3),(row.successes??row.passes)+"/"+n];
  });
  const panel=document.createElement("div");panel.className="two";
  function card(title,intro,body,explanation) {
    const article=document.createElement("article");article.className="text";
    const h=document.createElement("h3"),p=document.createElement("p"),q=document.createElement("p");
    h.textContent=title;p.textContent=intro;q.textContent=explanation;
    article.append(h,p,body,q);panel.append(article);
  }
  card("Do the modeling choices matter?",
    "Same fixed readings, different fits. Mean CoPc errors in meV at 15 s, six noisy runs. Smaller is better.",
    resultTable(headings,rows(comparisons,real,r.groups["real/noisy"].seeds.length)),
    "The spatially varying bulk model reduced bulk RMSE from "+synthetic.cubic.bulk.toFixed(2)+" to "+
    synthetic.range.bulk.toFixed(2)+" meV on a synthetic surface with a structured background. It worsened contrast on CoPc.");
  card("What if the instrument changes?",
    "One simulator setting changed at a time, without telling the estimator. Mean CoPc errors in meV at 15 s, six new paired noise runs.",
    resultTable(headings,rows(changes,m.summary,m.seeds.length)),
    "These settings test sensitivity to a slower height response, a larger quality factor or a weaker integral gain in the phase-locked loop (PLL). They are not a calibration of real hardware.");
  $("sensitivity").replaceChildren(panel);
}
