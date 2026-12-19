"use strict";
const $ = id => document.getElementById(id);
const {profile,diagnostics,frames,gold} = JSON.parse($("data").textContent);
const fields = [
  ["CsUnc","Spherical aberration","mm"],["convTEM","Convergence angle","mrad"],
  ["Cc","Chromatic aberration *","mm"],["dE","Energy spread *","eV"],
  ["magCal","Field of view / nominal","×"],["camLCal","Camera length / nominal","×"],
  ["ellip","Ellipticity",""],["ellipAng","Ellipticity axis","°"],
  ["scanAspect","Scan aspect ratio",""],["scanShear","Scan shear","°"],["sourceSize","Source width","Å"]
];
for(const [key,name,unit] of fields){
  const row = $("parameters").insertRow();
  row.insertCell().textContent=name;
  row.insertCell().textContent=profile[key].toFixed(6)+" "+unit;
  row.title=key;
}
let track="A", selected=2;
const views={A:{zoom:1,x:.5,y:.5}, B:{zoom:1,x:.5,y:.5}};
const panels={A:["observed","fitted","residual"], B:["experiment","simulation"]};
const sources=new Map();
function prepare(id,size,encoded){
  const src=document.createElement("canvas");
  src.width=src.height=size;
  const ctx=src.getContext("2d"), image=ctx.createImageData(size,size);
  const bytes=atob(encoded);
  if(bytes.length!==size*size) throw new Error("Invalid image dimensions");
  for(let i=0;i<bytes.length;i++){
    const v=bytes.charCodeAt(i);
    image.data.set([v,v,v,255],4*i);
  }
  ctx.putImageData(image,0,0);
  sources.set(id,src);
}
function redraw(){
  const view=views[track], half=.5/view.zoom;
  for(const key of ["x","y"]) view[key]=Math.max(half,Math.min(1-half,view[key]));
  $("zoomLevel").value=view.zoom+"×";
  $("minus").disabled=view.zoom===1;
  $("plus").disabled=view.zoom===8;
  for(const id of panels[track]){
    const canvas=$(id), src=sources.get(id), n=src.width;
    const ctx=canvas.getContext("2d");
    if(canvas.width!==n*3)canvas.width=canvas.height=n*3;
    ctx.imageSmoothingEnabled=false;
    const size=canvas.width;
    ctx.drawImage(src,n*(view.x-half),n*(view.y-half),2*n*half,2*n*half,0,0,size,size);
    canvas.classList.toggle("magnified",view.zoom>1);
    if(track==="B" && $("overlay").checked){
      const ring=gold.rings[selected];
      const circle=(r,color,dash)=>{
        ctx.strokeStyle=getComputedStyle(canvas).getPropertyValue(color).trim();
        ctx.lineWidth=2.5;
        ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.arc(size*(.5+(.5-view.x)*view.zoom),size*(.5+(.5-view.y)*view.zoom),
                r*size*view.zoom/n,0,2*Math.PI);
        ctx.stroke();
      };
      if(id==="experiment")circle(ring.measured,"--a",[]);
      circle(ring.predicted,"--b",[9,7]);
    }
  }
}
function zoom(factor){
  const view=views[track];
  if(!factor)Object.assign(view,{zoom:1,x:.5,y:.5});
  else view.zoom=Math.min(8,Math.max(1,view.zoom*factor));
  redraw();
}
$("plus").onclick=()=>zoom(2);
$("minus").onclick=()=>zoom(.5);
$("fit").onclick=()=>zoom(0);
for(const id of Object.values(panels).flat()){
  const el=$(id);
  el.tabIndex=0;
  let drag;
  el.onpointerdown=e=>{
    if(e.button!==0 || (views[track].zoom===1 && track==="A"))return;
    el.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,view:{...views[track]}};
  };
  el.onpointerup=e=>{
    if(track!=="B" || !drag || Math.hypot(e.clientX-drag.x,e.clientY-drag.y)>5)return;
    const rect=el.getBoundingClientRect(), view=views.B;
    const x=view.x-.5+((e.clientX-rect.left)/rect.width-.5)/view.zoom;
    const y=view.y-.5+((e.clientY-rect.top)/rect.height-.5)/view.zoom;
    const r=256*Math.hypot(x,y);
    const key=id==="experiment"?"measured":"predicted";
    const distances=gold.rings.map(ring=>Math.abs(r-ring[key]));
    const nearest=Math.min(...distances);
    if(nearest<=5)chooseRing(distances.indexOf(nearest));
  };
  el.onlostpointercapture=()=>{drag=null};
  el.onpointermove=e=>{
    if(!drag||views[track].zoom===1||!el.hasPointerCapture(e.pointerId))return;
    const scale=el.getBoundingClientRect().width*drag.view.zoom;
    views[track].x=drag.view.x+(drag.x-e.clientX)/scale;
    views[track].y=drag.view.y+(drag.y-e.clientY)/scale;
    redraw();
  };
  el.onkeydown=e=>{
    const v=views[track], step=.1/v.zoom;
    if(e.key==="+"||e.key==="=")zoom(2);
    else if(e.key==="-")zoom(.5);
    else if(e.key==="Home")zoom(0);
    else if(e.key==="ArrowLeft")v.x-=step;
    else if(e.key==="ArrowRight")v.x+=step;
    else if(e.key==="ArrowUp")v.y-=step;
    else if(e.key==="ArrowDown")v.y+=step;
    else return;
    e.preventDefault();
    redraw();
  };
}
function showFrame(){
  const i=$("frame").selectedIndex, item=frames[i];
  for(const key of panels.A)prepare(key,item.size,item[key]);
  $("prev").disabled=i===0;
  $("next").disabled=i===frames.length-1;
  $("position").textContent="Image "+(i+1)+" of "+frames.length;
  $("details").textContent=item.size+" × "+item.size+" px · Shared "+(item.log?"log":"linear")+" scale · Residual RMS "+item.rms.toFixed(3)+" σ";
  redraw();
}
frames.forEach((f,i)=>$("frame").add(new Option(f.name,String(i))));
$("frame").onchange=showFrame;
$("prev").onclick=()=>{$("frame").selectedIndex--;showFrame()};
$("next").onclick=()=>{$("frame").selectedIndex++;showFrame()};
showFrame();
const slider=$("energy");
slider.min=diagnostics.curve[2].dE;
slider.max=diagnostics.curve[0].dE;
$("minimum").textContent=Number(slider.min).toFixed(3)+" eV";
$("maximum").textContent=Number(slider.max).toFixed(3)+" eV";
const blur=e=>Math.hypot(e/(2.355*200000),profile.dVV,2*profile.dII);
function update(){
  const e=Number(slider.value);
  const c=profile.Cc*blur(profile.dE)/blur(e);
  $("de").value=e.toFixed(4);
  $("cc").value=c.toFixed(4);
  $("width").value=diagnostics.spread_A.toFixed(3);
  slider.setAttribute("aria-valuetext",e.toFixed(4)+" eV, Cc "+c.toFixed(4)+" mm");
}
$("check").textContent="Maximum pixel difference at the two simulated endpoints: "+Math.max(...diagnostics.endpoint_max_delta).toPrecision(3)+". The slider follows the model equation.";
slider.oninput=update;
$("reset").onclick=()=>{slider.value=profile.dE;update()};
$("reset").click();
$("download").onclick=()=>{
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob([JSON.stringify(track==="B"?gold.profile:profile,null,2)],{type:"application/json"}));
  link.download=track==="B"?"gold.profile.json":"mystery-A.profile.json";
  document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
$("plot").onchange=()=>{
  const sel=$("plot");
  $("goldImage").alt=sel.selectedOptions[0].textContent+" for experimental gold and TEM-view";
  $("goldImage").src="data:image/png;base64,"+gold[sel.value];
};
$("camera").textContent=gold.camera.toFixed(2)+" mm";
gold.medians.forEach((v,i)=>{
  const row=$("batches").insertRow();
  row.insertCell().textContent=[1,4,16,32][i];
  row.insertCell().textContent=v.toFixed(3);
});
$("method").onclick=()=>$("guide").showModal();
$("figures").onclick=()=>{$("plot").onchange();$("plots").showModal()};
$("overlay").onchange=redraw;
const ringButtons=[];
function chooseRing(index){
  selected=index;
  const r=gold.rings[index];
  ringButtons.forEach((button,j)=>button.setAttribute("aria-pressed",String(index===j)));
  $("ringDetails").textContent="Au "+r.label+" · "+(r.label==="220"?
    "Calibration ring. Its measured radius sets the scale for the other four rings.":
    "Measured − predicted = "+signed(r.error)+" px. This ring was held out of calibration.");
  $("sectorTitle").textContent="Intensity around Au "+r.label;
  const box=$("sectors");
  box.replaceChildren();
  const max=Math.max(...r.sectors.flat());
  r.sectors.forEach((values,j)=>{
    const label=document.createElement("p");
    label.textContent=(j?"TEM-view":"Experiment")+" · CV "+r.variation[j].toFixed(3);
    const chart=document.createElement("div");
    chart.className="series "+(j?"predicted":"measured");
    chart.setAttribute("role","img");
    chart.setAttribute("aria-label",label.textContent+" · relative intensity by angle");
    values.forEach((v,i)=>{
      const bar=document.createElement("span");
      bar.style.height=(100*v/max)+"%";
      bar.title=(i*10)+"–"+((i+1)*10)+"° · "+v.toFixed(3)+" × mean";
      chart.append(bar);
    });
    box.append(label,chart);
  });
  const axis=document.createElement("div");
  axis.className="ends";
  for(const tick of ["0°","90°","180°","270°","360°"]){
    const t=document.createElement("span");t.textContent=tick;axis.append(t);
  }
  box.append(axis);
  if(track==="B") redraw();
}
function signed(x){return (x>0?"+":"")+x.toFixed(3)}
gold.rings.forEach((r,i)=>{
  const row=$("rings").insertRow(), button=document.createElement("button");
  button.textContent=r.label;
  button.setAttribute("aria-label","Inspect Au "+r.label);
  row.insertCell().append(button);
  row.insertCell().textContent=r.measured.toFixed(3);
  row.insertCell().textContent=r.predicted.toFixed(3);
  row.insertCell().textContent=r.label==="220"?"Fit":signed(r.error);
  row.onclick=()=>chooseRing(i);
  ringButtons.push(button);
});
$("scale").textContent="Reciprocal scale · "+gold.scale.toFixed(6)+" Å⁻¹/px";
const errors=gold.rings.filter(r=>r.label!=="220").map(r=>Math.abs(r.error));
$("errorSummary").textContent="Largest absolute error across the four check rings · "+Math.max(...errors).toFixed(3)+" px";
panels.B.forEach((id,i)=>prepare(id,256,gold.images[i]));
chooseRing(selected);
function switchTrack(key){
  track=key;
  for(const k of ["A","B"]){
    $("track"+k).hidden=k!==track;
    $("tab"+k).setAttribute("aria-pressed",String(k===track));
  }
  $("download").textContent=key==="A"?"Export Mystery A JSON":"Export gold JSON";
  redraw();
}
for(const key of ["A","B"])$("tab"+key).onclick=()=>switchTrack(key);
switchTrack("A");
