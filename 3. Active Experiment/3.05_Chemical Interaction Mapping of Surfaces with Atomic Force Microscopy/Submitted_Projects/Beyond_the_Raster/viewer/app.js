"use strict";
const $=id=>document.getElementById(id);
const views={
  feedback:["How does feedback change the next batch?","Replay a recorded TipVoxel scan and inspect the score for each candidate. No new measurements enter between the four choices."],
  spectra:["Site-resolved FM-AFM and STM spectroscopy","Start with three individual pixels, then select one site to compare the dense and sparse reconstructions."],
  replay:["What can 300 readings resolve?","In 15 simulated seconds, the fixed scan recovered broad contrast but reversed a smaller energy difference."],
  decision:["A smaller difference changes the experiment","Can changing where we measure recover the ordering of the center and its surrounding ring?"],
  physics:["How the microscope becomes an energy map","A quantitative measurement model, with explicit limits on what can be inferred."],
  probe:["One molecule, two signals","Click either map to compare frequency shift and current at the same site. Move the height slider to follow the probe."],
  cut:["A vertical slice through the sample","Choose XZ or YZ, then move the fixed coordinate to scan across the molecule."],
  volume:["Three intersecting slices","Inspect the experimental grid in physical coordinates. Height is distance from the closest plane, not signal strength."],
  field:["Across all 40,000 lateral sites","Field statistics use all 3,001 heights, even in preview mode. The noise profiles contain 38 calibration values per channel."],
  study:["Can 300 readings recover chemical contrast?","Noisy TipVoxel simulation on CoPc/Au(111). These plots compare reconstructed energy, not the two experimental input channels."],
  source:["Cobalt phthalocyanine on gold","Processed FM-AFM and STM data from Dogan, Zahl, Altman and Schwarz · Zenodo 25105350."]
};
const ink="#e6edf3", teal="#90b0ff", copper="#ffb000", grid="#2a3544";
const units=["Hz","pA"], names=["Δf","I"], hues=[teal,copper];
const currentScale=[[0,"#111429"],[.012,"#493981"],[.038,"#785ef0"],[.09,"#bc4ca7"],
                    [.19,"#dc267f"],[.38,"#fe6100"],[.64,"#ffb000"],[1,"#fff0c8"]];
const fixedRanges=[[DATA.attrs.frequency_shift_min,DATA.attrs.frequency_shift_max],[0,DATA.attrs.current_max*1000]];
const axis={gridcolor:grid,zeroline:false,tickfont:{size:11},ticks:"outside",ticklen:3,tickcolor:"#93a9b0",automargin:true};
const config={displaylogo:false,showLink:false,displayModeBar:"hover",scrollZoom:false,
  modeBarButtonsToRemove:["select2d","lasso2d","sendDataToCloud","toggleSpikelines","autoScale2d"],
  toImageButtonOptions:{format:"png",scale:2,filename:"CoPc"}};
let preview, data, page="replay", x=100, y=100, k=0, timer=0, pending=false;
let webGLAvailable;
let activeProfiles=[], activePlanes=[], lastXY="", lastK=-1, lastPlaneMode="";
const fmt=(v,n=5)=>Number(v.toPrecision(n)).toString();
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const nearest=(levels,target)=>levels.reduce((a,b)=>Math.abs(b-target)<Math.abs(a-target)?b:a);
const selectedZ=()=>distance(k).toFixed(2);
function notify(message="",error=false) {
  $("notice").textContent=message; $("notice").hidden=!message;
  $("notice").classList.toggle("error",error);
}
function plot(id,traces,layout={},onClick=null) {
  const el=$(id);
  const settings={autosize:true,hovermode:"closest",font:{family:"Segoe UI,Arial,sans-serif",color:ink,size:12},
    margin:{l:57,r:25,t:15,b:47},showlegend:false,dragmode:"zoom",paper_bgcolor:"#151b23",plot_bgcolor:"#151b23",
    hoverlabel:{bgcolor:"#0d1117",bordercolor:"#648fff",font:{family:"Segoe UI,Arial,sans-serif",color:ink,size:13}},...layout};
  const options={...config,scrollZoom:id==="space"};
  if(el.classList.contains("spark")) options.displayModeBar=false;
  const promise=Plotly.react(el,traces,settings,options);
  if (onClick && !el.hasClick) {
    el.on("plotly_click",ev=>{if(ev.points?.length) { stop(); onClick(ev.points[0]); }});
    el.hasClick=true;
  }
  promise.catch(err=>notify("Unable to draw a panel: "+err.message,true));
}
function xyAxes(xTitle,yTitle) {
  return {xaxis:{...axis,title:{text:xTitle,standoff:7,font:{size:12}}},
          yaxis:{...axis,title:{text:yTitle,standoff:6,font:{size:12}}}};
}
function ring(a,b) {
  return {type:"scatter",mode:"markers",x:[a],y:[b],hoverinfo:"skip",
    marker:{size:12,color:"rgba(15,32,49,.38)",line:{color:"#ffffff",width:2}}};
}
function heat(c,values,zAxis,cutAxis) {
  const spec={type:"heatmap",x:lateral,y:zAxis,z:values,colorscale:c?currentScale:ibmScale,
    zsmooth:false,showscale:true,colorbar:{thickness:10,len:.99,x:1.025,xpad:2,tickfont:{size:10},
      nticks:6,tickformat:".3~g",outlinewidth:0,title:{text:units[c],side:"top",font:{size:11}}},
    hovertemplate:cutAxis+" %{x:.1f} Å · "+(zAxis===lateral?"y":"z")+" %{y:.2f} Å<br>"+
      names[c]+" %{z:.6g} "+units[c]+"<extra></extra>"};
  if ($("colors").value==="fixed" || values.every(row=>row.every(v=>v===values[0][0]))) {
    spec.zmin=fixedRanges[c][0]; spec.zmax=fixedRanges[c][1]; spec.zauto=false;
  }
  return spec;
}
function mapLayout(xTitle,yTitle,square) {
  const axes=xyAxes(xTitle,yTitle);
  if(square){
    Object.assign(axes.xaxis,{range:[-.05,19.95],constrain:"domain"});
    Object.assign(axes.yaxis,{range:[-.05,19.95],scaleanchor:"x",scaleratio:1,constrain:"domain"});
  }
  return {...axes,margin:{l:45,r:65,t:13,b:47},dragmode:"zoom"};
}
function drawProbe() {
  const xy=x+","+y, mode=$("colors").value;
  const changed=(lastK!==k || lastPlaneMode!==mode);
  if (lastXY!==xy) activeProfiles=[0,1].map(c=>data.profile(c,x,y));
  if (lastK!==k) activePlanes=[0,1].map(c=>data.plane(c,k));
  const n=activeProfiles[0].levels.length;
  $("points").textContent=n.toLocaleString("en-US")+" heights · selected site";
  [0,1].forEach(c=>{
    const s=scale(c), val=activePlanes[c][y*200+x]*s, id="map"+c;
    $(c?"current":"df").textContent=fmt(val)+" "+units[c];
    if (changed || !$(id).data) {
      const rows=range200.map(row=>Array.from(activePlanes[c].subarray(row*200,row*200+200),a=>a*s));
      plot(id,[heat(c,rows,lateral,"x"),ring(x/10,y/10)],
           {...mapLayout("x (Å)","y (Å)",true),uirevision:"xy-"+mode},pt=>{
             x=clamp(Math.round(pt.x*10),0,199); y=clamp(Math.round(pt.y*10),0,199); render();
           });
    } else Plotly.restyle($(id),{x:[[x/10]],y:[[y/10]]},[1]);
    const p=activeProfiles[c], short=p.levels.length<100, limit=+$("profileRange").value;
    const hover="z %{x:.2f} Å<br>"+names[c]+" %{y:.6g} "+units[c]+"<extra></extra>";
    const line={type:"scatter",mode:short?"lines+markers":"lines",x:p.levels.map(distance),
      y:Array.from(p.values,v=>v*s),marker:{size:4},line:{width:2.2,color:hues[c]},hovertemplate:hover};
    const point={type:"scatter",mode:"markers",x:[distance(k)],y:[val],marker:{size:10,color:hues[c],
      line:{color:"white",width:1.8}},cliponaxis:false,hovertemplate:hover};
    const axes=xyAxes("Relative height z (Å)",names[c]+" ("+units[c]+")");
    axes.xaxis.range=[0,limit];
    plot("line"+c,[line,point],{...axes,margin:{l:60,r:22,t:13,b:44},
      uirevision:xy+"-"+limit,shapes:[{type:"line",x0:distance(k),x1:distance(k),y0:0,y1:1,
        yref:"paper",line:{width:1,color:"#718696",dash:"dot"},layer:"below"}]},
      pt=>{setHeight(Math.round(pt.x*100));render();});
  });
  lastXY=xy; lastK=k; lastPlaneMode=mode;
}
function drawCuts() {
  const xz=$("direction").value==="xz", a=xz?"x":"y", b=xz?"y":"x", fixed=xz?y:x;
  const levels=data.levels.filter(j=>j<=100*Number($("cutRange").value));
  $("cutLabel").textContent="Fixed "+b+" = "+(fixed/10).toFixed(1)+" Å · "+levels.length.toLocaleString("en-US")+" planes";
  [0,1].forEach(c=>{
    const matrix=data.section(c,xz,fixed,levels);
    if(c) for(const row of matrix) for(let i=0;i<row.length;i++) row[i]*=1000;
    const traces=[heat(c,matrix,levels.map(distance),a)];
    if(k<=levels.at(-1)) traces.push(ring((xz?x:y)/10,distance(k)));
    plot("cut"+c,traces,mapLayout(a+" (Å)","Relative height z (Å)",false),pt=>{
      const value=clamp(Math.round(pt.x*10),0,199);
      if(xz) x=value; else y=value;
      setHeight(Math.round(pt.y*100)); render();
    });
  });
}
function drawVolume() {
  if (webGLAvailable===undefined) {
    const canvas=document.createElement("canvas");
    const gl=canvas.getContext("webgl2") || canvas.getContext("webgl");
    webGLAvailable=!!gl;
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
  }
  if (!webGLAvailable) {
    $("noGL").hidden=false; $("space").hidden=true; return;
  }
  const c=+$("signal").value, top=+$("volumeRange").value*100;
  const every=(items,step,include)=>items.filter((v,i)=>i%step===0 || v===include || i===items.length-1);
  const xs=every(range200,2,x),ys=every(range200,2,y);
  const levels=every(data.levels.filter(j=>j<=top),data.full?10:1,k);
  const values=data.plane(c,k), xz=data.section(c,true,y,levels), yz=data.section(c,false,x,levels);
  const spec={type:"surface",colorscale:c?currentScale:ibmScale,cmin:fixedRanges[c][0],cmax:fixedRanges[c][1],
    lighting:{ambient:1,diffuse:0,specular:0,fresnel:0},colorbar:{title:{text:units[c]},len:.72,thickness:12},
    hovertemplate:"x %{x:.1f} · y %{y:.1f} · z %{z:.2f} Å<br>"+names[c]+" %{customdata:.6g} "+units[c]+"<extra></extra>"};
  function surface(u,v,coords,signal,bar) {
    const vertices=v.map((b,j)=>u.map(a=>coords(a,b,j)));
    const values=v.map((b,j)=>u.map(a=>signal(a,b,j)*scale(c)));
    const dim=n=>vertices.map(row=>row.map(point=>point[n]));
    return {...spec,x:dim(0),y:dim(1),z:dim(2),customdata:values,surfacecolor:values,showscale:bar};
  }
  const slices=[surface(xs,ys,(i,j)=>[i/10,j/10,distance(k)],(i,j)=>values[j*200+i],true),
    surface(xs,levels,(i,j)=>[i/10,y/10,distance(j)],(i,_,j)=>xz[j][i],false),
    surface(ys,levels,(i,j)=>[x/10,i/10,distance(j)],(i,_,j)=>yz[j][i],false)];
  const coord=title=>({title:{text:title},showbackground:true,backgroundcolor:"#151b23",gridcolor:"#364458"});
  plot("space",slices,{margin:{l:6,r:5,t:5,b:10},dragmode:"orbit",scene:{aspectmode:"data",uirevision:"camera",
    xaxis:coord("x (Å)"),yaxis:coord("y (Å)"),zaxis:coord("Relative z (Å)"),
    camera:{eye:{x:1.58,y:1.63,z:1.1}}}});
}
const legend={orientation:"h",x:0,y:1.12,font:{size:11}};
function drawField() {
  const stat=$("stat").value, end=+$("fieldRange").value;
  $("fieldNote").textContent={
    mean:"The line is the lateral mean. Shading spans the minimum to maximum at each height, not a confidence interval.",
    sd:"Lateral SD measures differences across the image, including the molecule. Noise σ comes from four 15 × 15 corner regions and is not the same quantity.",
    noise:"Each marker is a supplied calibration value. The dotted line connects the measurements; it is not a detector model."
  }[stat];
  [0,1].forEach(c=>{
    const ch=DATA.channels[c], s=scale(c), unit=units[c], traces=[];
    const curve=(name,a,cal=false)=>({type:"scatter",name,mode:cal?"lines+markers":"lines",
      x:(cal?DATA.heights:fullGrid).map(distance),y:a.map(v=>v*s),marker:{size:6},
      line:{color:cal?ink:hues[c],width:cal?1.5:2,dash:cal?"dot":"solid"},
      hovertemplate:name+": %{y:.6g} "+unit+"<br>z = %{x:.2f} Å<extra></extra>"});
    if(stat==="mean") {
      const lo=curve("Minimum",ch.stats[0]), hi=curve("Maximum",ch.stats[1]);
      lo.line.width=hi.line.width=.7;
      hi.fill="tonexty";hi.fillcolor=c?"rgba(255,176,0,.15)":"rgba(100,143,255,.17)";
      traces.push(lo,hi,curve("Mean",ch.stats[2]));
    } else {
      if(stat==="sd") traces.push(curve("Lateral SD",ch.stats[3]));
      traces.push(curve("Noise σ",ch.sigma,true));
    }
    const axes=xyAxes("Relative height z (Å)",unit);
    axes.xaxis.range=[0,end];
    plot("field"+c,traces,{...axes,showlegend:true,legend,margin:{t:45,r:24,b:53,l:72}});
  });
}
function drawStudy() {
  const cost=$("cost").value, study=DATA.study;
  const labels={raster:"Settled raster",uniform:"Uniform",fixed:"Fixed physics",adaptive:"Adaptive"};
  const colors=["#bdc8d8",copper,"#648fff","#fb72b5"];
  ["total","near_contrast"].forEach((metric,i)=>{
    const traces=Object.entries(labels).map(([key,name],j)=>{
      const pts=study.groups[key].curve;
      return {type:"scatter",mode:"lines+markers",name,x:pts.map(p=>p[cost]),y:pts.map(p=>p[metric]),
        line:{color:colors[j],width:2},marker:{size:j===2?10:6,symbol:j===2?"diamond-open":"circle"},
        customdata:pts.map(p=>[p.seconds,p.n,p[metric+"_sd"],p.successes]),
        hovertemplate:name+" · %{customdata[0]} s / %{customdata[1]} readings<br>RMSE %{y:.3f} meV"+
                     "<br>Run SD %{customdata[2]:.3f} meV<br>Joint passes %{customdata[3]}/6<extra></extra>"};
    });
    const target=study.targets[metric];
    const axes=xyAxes(cost==="seconds"?"Simulated seconds":"Readings","RMSE (meV)");
    Object.assign(axes.yaxis,{type:"log",tickmode:"array",tickvals:[10,12.5,20,30,50,75,100],range:[.92,2.09]});
    Object.assign(axes.xaxis,{tickmode:"array",tickvals:study.groups.fixed.curve.map(p=>p[cost])});
    plot(i?"contrast":"energy",traces,{...axes,showlegend:true,legend,margin:{b:52,l:66,r:18,t:70},
      shapes:[guide(cost==="seconds"?15:300,"#899ab1"),
        {type:"line",x0:0,x1:1,xref:"paper",y0:target,y1:target,line:{color:"#bdacff",dash:"dash",width:1.5}}]});
  });
  const r=study.replication.fixed, stop=study.groups.adaptive.online;
  $("findings").innerHTML="<article class='text'><h3>15 simulated seconds · 300 readings</h3>"+
    "<p>Both physics-based scans first met our 50 meV total and 12.5 meV contrast limits at 15 s on all six primary runs. Neither conventional baseline met both by 45 s.</p>"+
    "<p>On "+r.n+" fresh noise seeds, the fixed scan passed "+r.passed+"/"+r.n+". Mean errors: "+
    r.total.toFixed(2)+" meV total and "+r.near_contrast.toFixed(2)+" meV contrast. Same sample, not new molecules.</p></article>"+
    "<article class='text'><h3>Why we recommend the fixed scan</h3>"+
    "<p>Adaptation did not reach the target sooner. Its automatic stop came at "+stop.seconds[0]+
    " s, when "+stop.successes+"/6 runs met both criteria. Mean contrast error was "+stop.near_contrast.toFixed(3)+
    " meV. A pass seen earlier by the offline evaluator was not a reliable signal to stop.</p>"+
    "<p>Hover for run-to-run variability. Double-click a legend entry to isolate a method.</p></article>";
}
function drawSource() {
  function table(id,head,rows) {
    const t=document.createElement("table");
    for(const [i,row] of [head,...rows].entries()){
      const r=t.insertRow();
      for(const v of row) {
        const el=document.createElement(i?"td":"th");
        el.textContent=Array.isArray(v)?v.join(", "):String(v);r.append(el);
      }
    }
    $(id).replaceChildren(t);
  }
  table("inventory",["Dataset","Shape","Type"],DATA.arrays);
  table("attributes",["Attribute","Stored value"],Object.entries(DATA.attrs));
  $("digest").textContent=DATA.file+" · SHA-256: "+DATA.hash;
}
function setHeight(value) {
  k=nearest(data.levels,clamp(Math.round(value),0,3000));
  if(k>500) for(const id of ["profileRange","cutRange","volumeRange"]) $(id).value="30";
}
function render() {
  if(pending)return;
  pending=true;
  requestAnimationFrame(()=>{
    pending=false;
    $("x").value=(x/10).toFixed(1); $("y").value=(y/10).toFixed(1); $("z").value=selectedZ();
    $("height").max=data.levels.length-1; $("height").value=data.levels.indexOf(k);
    $("height").setAttribute("aria-valuetext",selectedZ()+" angstroms");
    $("coord").textContent="[y, x, z] = ["+y+", "+x+", "+k+"]";
    $("scope").textContent=data.full?"Verified HDF5 · 3,001 planes, 0.01 Å steps":
       "Embedded: 38 full-width planes from 0 to 30 Å. Height snaps to the nearest included plane.";
    $("palette").hidden=page==="volume";
    $("sourceBadge").textContent=data.full?"Full · 3,001 heights":"Preview · 38 heights";
    $("open").textContent=data.full?"Use preview":"Load full HDF5";
    try {
      ({replay:drawReplay,feedback:drawPlan,spectra:drawSpectra,decision:drawDecision,physics:drawPhysics,probe:drawProbe,cut:drawCuts,
        volume:drawVolume,field:drawField,study:drawStudy,source:drawSource})[page]();
      syncLocation();
    } catch(err){notify("Viewer error: "+err.message,true);console.error(err);}
  });
}
function stop() {
  clearInterval(timer);timer=0;
  $("playPlan").textContent="▶ Play choices";
  $("playPlan").setAttribute("aria-label","Play site selection");
  $("runReplay").textContent="▶"; $("runReplay").setAttribute("aria-label","Play scan replay");
  $("play").textContent="▶"; $("play").setAttribute("aria-label","Play height sweep");
}
function navigate(key) {
  stop(); page=key;
  for(const button of document.querySelectorAll("nav button")){
    button.classList.toggle("active",button.dataset.page===key);
    button.setAttribute("aria-pressed",String(button.dataset.page===key));
  }
  for(const view of document.querySelectorAll(".view"))view.hidden=view.id!==key;
  $("selection").hidden=!["probe","cut","volume"].includes(key);
  $("play").hidden=key!=="probe";
  $("reset").hidden=key==="source";
  $("open").hidden=$("sourceBadge").hidden=!["source","probe","cut","volume","field"].includes(key);
  [$("title").textContent,$("subtitle").textContent]=views[key];
  if(key==="probe") lastK=-1;
  render();
}
function saveProfile() {
  const rows=["x_A,y_A,z_relative_A,delta_f_Hz,current_pA"];
  activeProfiles[0].levels.forEach((lev,i)=>rows.push([x/10,y/10,distance(lev),
    activeProfiles[0].values[i],activeProfiles[1].values[i]*1000].join(",")));
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.join("\r\n")],{type:"text/csv"}));
  a.download="CoPc_x"+(x/10).toFixed(1)+"_y"+(y/10).toFixed(1)+"_angstrom.csv";a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
function bind() {
  bindReplay();
  bindEvidence();
  document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>navigate(b.dataset.page));
  $("height").oninput=ev=>{stop();setHeight(data.levels[ev.target.value]);render();};
  for(const id of ["x","y","z"]) $(id).onchange=ev=>{
    stop();const v=ev.target.valueAsNumber;
    if(Number.isFinite(v)){
      if(id==="z")setHeight(v*100);
      else {const i=clamp(Math.round(v*10),0,199); if(id==="x")x=i;else y=i;}
    }
    render();
  };
  $("center").onclick=()=>{stop();x=y=100;render();};
  $("corner").onclick=()=>{stop();x=y=20;render();};
  document.querySelectorAll("select").forEach(s=>s.onchange=()=>{
    if(s.id==="balanceLimit") return drawBalance(DATA.study.balance);
    stop();if(["profileRange","cutRange","volumeRange"].includes(s.id) && +s.value*100<k) setHeight(0);
    render();
  });
  $("play").onclick=()=>{
    if(timer){stop();return;}
    if(k===3000)setHeight(0);
    $("play").textContent="Ⅱ"; $("play").setAttribute("aria-label","Pause height sweep");
    render();
    timer=setInterval(()=>{
      const next=DATA.heights.find(t=>t>k);
      if(next===undefined){stop();return;}
      setHeight(next);render();
    },340);
  };
  $("csv").onclick=saveProfile;
  $("reset").onclick=()=>{
    stop();x=y=100;k=0;lastXY="";lastK=-1;
    document.querySelectorAll("select").forEach(s=>s.selectedIndex=0);
    $("planZoom").checked=false;
    resetReplay();
    for(const chart of document.querySelectorAll(".view .js-plotly-plot")){
      Plotly.purge(chart);chart.hasClick=false;
    }
    render();
  };
  $("open").onclick=()=>{
    stop();
    if(data.full) {data=preview;setHeight(k);lastXY="";lastK=-1;notify();render();}
    else $("file").click();
  };
  $("file").onchange=async event=>{
    const file=event.target.files[0];if(!file)return;
    $("open").disabled=true;notify("Checking the original file locally. Nothing is uploaded.");
    try{
      data=await Original.open(file);lastXY="";lastK=-1;notify();render();
    } catch(err){notify(err.message+" The embedded preview is still available.",true);}
    finally{event.target.value=""; $("open").disabled=false;}
  };
  let timerResize;
  window.addEventListener("resize",()=>{
    clearTimeout(timerResize);
    timerResize=setTimeout(()=>document.querySelectorAll(".view:not([hidden]) .js-plotly-plot").forEach(el=>Plotly.Plots.resize(el)),110);
  });
}
async function init() {
  if(!window.Plotly)throw Error("Plotly could not start. Download the HTML file and open it in a browser.");
  if(!window.DecompressionStream)throw Error("Please use a current version of Chrome, Edge, Firefox or Safari.");
  const [channels]=await Promise.all([Promise.all(DATA.channels.map(c=>unpack(c.planes))),prepareReplay()]);
  for(const channel of DATA.channels) delete channel.planes;
  data=preview=new Preview(channels);
  bind();notify();$("app").hidden=false;
  const initial=new URLSearchParams(location.search).get("view");
  navigate(Object.hasOwn(views,initial)?initial:"replay");
}
init().catch(err=>notify(err.message,true));
