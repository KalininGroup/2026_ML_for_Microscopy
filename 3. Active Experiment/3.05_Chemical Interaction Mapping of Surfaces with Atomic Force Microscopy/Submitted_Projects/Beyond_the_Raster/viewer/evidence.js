"use strict";
// All plots are replays. These data never reach an acquisition policy.
const evidence=DATA.evidence;
const evidenceParams={
  feedback:{after:"planBatch",height:"planHeight",choice:"planStep"},
  spectra:{site:"specSite",range:"specRange"},
  physics:{reads:"gridBudget",offset:"maskOffset"}
};
function bindEvidence(){
  const q=new URLSearchParams(location.search);
  for(const h of new Set(evidence.plans.map(p=>p.height))) $("planHeight").add(new Option(h+" Å",h));
  evidence.audit.offsets.forEach(([x,y],i)=>{
    const offset=x||y;
    $("maskOffset").add(new Option(i?(x?"x ":"y ")+(offset>0?"+":"")+offset+" Å":"None",i));
  });
  if(q.get("view")==="decision"){
    const seconds=Number(q.get("seconds"));
    if([5,10,15].includes(seconds)) $("decisionStep").value=seconds/5-1;
    if([...$("decisionRegion").options].some(o=>o.value===q.get("region"))) $("decisionRegion").value=q.get("region");
  }
  for(const [key,id] of Object.entries(evidenceParams[q.get("view")]||{})){
    if([...$(id).options].some(o=>o.value===q.get(key))) $(id).value=q.get(key);
  }
  $("planZoom").checked=q.get("view")==="feedback" && q.get("zoom")==="1";
  $("seeEarly").onclick=()=>{
    $("decisionStep").value="1";$("decisionRegion").value="ring";
    navigate("decision");document.querySelector("nav").scrollIntoView({block:"start"});
  };
  $("planZoom").onchange=()=>{stop();render();};
  $("playPlan").onclick=()=>{
    if(timer){stop();return;}
    let frame=0;
    function advance(){
      $("planBatch").value=frame<4?"100":"200";
      $("planStep").value=frame%4;
      render();
      if(++frame===8)stop();
    }
    $("playPlan").textContent="Ⅱ Pause";
    $("playPlan").setAttribute("aria-label","Pause site selection");
    advance();timer=setInterval(advance,1450);
  };
  $("downloadSpectra").onclick=downloadSpectra;
}

function drawPlan(){
  const plan=evidence.plans.find(p=>p.after===+$("planBatch").value && p.height===+$("planHeight").value);
  const n=+$("planStep").value, step=plan.steps[n], zoom=$("planZoom").checked;
  const best=step.candidates[step.best];
  const previous=plan.steps.slice(0,n).map(s=>s.candidates[s.best]);
  const format=v=>v.toFixed(2), coord=([x,y])=>format(x)+", "+format(y);
  $("planTitle").textContent="Plan at z = "+plan.height+" Å · choice "+(n+1)+" / 4";
  $("planState").textContent="Seed "+evidence.seed+" · "+plan.paid.length+" sites measured at this height · "+
    "estimated ΔU(0): "+signed(plan.gap_meV)+" meV";
  function points(rows,name,color,symbol,size){
    return {type:"scatter",mode:"markers",name,x:rows.map(r=>r[0]),y:rows.map(r=>r[1]),
      marker:{color,symbol,size,line:{width:1.2,color:symbol==="circle-open"?ink:"#10161e"}},
      hovertemplate:name+"<br>x: %{x:.2f} Å · y: %{y:.2f} Å<extra></extra>"};
  }
  const score=step.candidates.map(c=>c[2]/best[2]);
  const candidates=points(step.candidates,"Candidate",score,"circle",score.map(v=>7+v*10));
  Object.assign(candidates.marker,{cmin:0,cmax:1,colorscale:[[0,"#526081"],[.5,"#785ef0"],[1,"#648fff"]]});
  candidates.customdata=score;
  candidates.hovertemplate="Relative priority: %{customdata:.4f}<br>"+candidates.hovertemplate;
  const layers=[candidates,points(plan.paid,"Measured",ink,"circle-open",12),
    points(plan.general,"Coverage plan","#b1bed1","x",12),points(previous,"Already planned",copper,"square",11),
    points([best],"Next choice",copper,"star",20)];
  const axes=xyAxes("x (Å)","y (Å)"), bounds=zoom?[6.4,13.5]:[0,20];
  Object.assign(axes.xaxis,{range:bounds,constrain:"domain"});
  Object.assign(axes.yaxis,{range:bounds,scaleanchor:"x",scaleratio:1,constrain:"domain"});
  const shapes=[1,3].map(r=>({type:"circle",x0:9.95-r,x1:9.95+r,y0:9.95-r,y1:9.95+r,
    layer:"below",line:{color:"#abb8cc",width:1.4,dash:"dot"}}));
  plot("planMap",layers,{...axes,shapes});
  const top=[...step.candidates].sort((a,b)=>b[2]-a[2]).slice(0,8);
  const ax=xyAxes("Relative priority","x, y (Å)");
  Object.assign(ax.xaxis,{range:[0,1.25],tickvals:[0,.25,.5,.75,1]});
  Object.assign(ax.yaxis,{type:"category",autorange:"reversed",showgrid:false});
  plot("planRank",[{type:"bar",orientation:"h",x:top.map(r=>r[2]/best[2]),y:top.map(coord),
    marker:{color:top.map(r=>r===best?copper:"#648fff")},text:top.map(r=>(r[2]/best[2]).toFixed(3)),
    textposition:"outside",textfont:{color:ink},customdata:top.map(r=>r[2]),
    hovertemplate:"x, y: %{y} Å<br>Raw priority: %{customdata:.6g}<extra></extra>"}],
    {...ax,margin:{l:110,r:12,t:15,b:47}});
  $("planReadout").textContent="Next: ("+coord(best)+") Å. Using "+plan.after+" previous readings, the controller ranks "+
    step.candidates.length+" remaining candidates. "+(zoom && best.slice(0,2).some(v=>v<bounds[0]||v>bounds[1])?
    "This choice is outside the enlarged center.":"The amber star marks its choice.");
}

const specLabels=[["df","specDf"],["current","specCurrent"],["force","specForce"],["energy","specEnergy"]];
function drawSpectra(){
  const s=evidence.spectra, all=$("specSite").value==="all", site=+$("specSite").value;
  const keys=Object.keys(s.sites), colors=[teal,copper,"#ff72b4"], styles=["solid","dash","dot"];
  const names=all?keys.map(k=>k+" ("+s.sites[k].join(", ")+") Å"):["Dense","Fixed · 15 s","Active · 15 s"];
  $("specLegend").replaceChildren(...names.map((name,i)=>{
    const tag=document.createElement("span");tag.style.color=colors[i];tag.textContent=["━ ","┄ ","··· "][i]+name;return tag;
  }));
  const max=+$("specRange").value, size=s.z.filter(v=>v<=max).length;
  for(const [key,id] of specLabels){
    const rows=names.flatMap((name,i)=>{
      const source=all?s.dense:[s.dense,s.fixed,s.active][i];
      if(!source[key]) return [];
      return [{type:"scatter",mode:"lines",name,x:s.z.slice(0,size),y:source[key][all?i:site].slice(0,size),
        line:{color:colors[i],width:2.4,dash:styles[i]},hovertemplate:name+": %{y:.5g} "+s.units[key]+"<extra></extra>"}];
    });
    const axes=xyAxes("Relative height z (Å)",s.units[key]);
    axes.xaxis.range=[0,max];
    plot(id,rows,{...axes,hovermode:"x unified",margin:{l:65,t:10,r:20,b:48}});
  }
  $("specReadout").textContent=all?
    "Select a site to inspect fixed and active predictions. A single pixel pair need not have the same energy ordering as the two regional averages.":
    "Solid: stored Δf and I, or their dense Δf inversion for Fz and U. Dashed and dotted: means of 12 sparse reconstructions. No STM current is predicted.";
}
function downloadSpectra(){
  const s=evidence.spectra;
  const lines=["site,x_A,y_A,z_A,source,df_Hz,I_pA,Fz_pN,U_meV"];
  Object.entries(s.sites).forEach(([name,[x,y]],i)=>{
    for(const source of ["dense","fixed","active"]){
      const series=s[source];
      s.z.forEach((z,j)=>lines.push([name,x,y,z,source,...specLabels.map(([k])=>series[k]?.[i][j]??"")].join(",")));
    }
  });
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([lines.join("\r\n")],{type:"text/csv"}));
  a.download="CoPc_three_sites.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}

function drawGridCheck(){
  const s=evidence.audit,i=+$("maskOffset").value,reads=$("gridBudget").value;
  const traces=[s.score,s.file].map((row,j)=>({
    type:"scatter",mode:"lines",x:s.upper_A,y:row.integral,name:j?"Stored · 0.1 Å":"Scoring · 0.3 Å",
    line:{color:j?copper:teal,width:2.5},hovertemplate:"%{y:.3f} meV at %{x:.2f} Å<extra>%{fullData.name}</extra>"}));
  plot("cumulative",traces,{...xyAxes("Upper integration limit (Å)","Contribution to ΔU(0) (meV)"),
    showlegend:true,legend:{orientation:"h",x:.04,y:1.2},margin:{t:43,r:16,b:48,l:58},
    shapes:[guide(5,"#a8b6c8","dot")]});
  const rows=[s.score,s.file].map((r,j)=>[j?"0.1 Å":"0.3 Å",signed(r.reference[i]),
    ...["fixed","targeted","active"].map(k=>r.methods[k][reads].agrees[i]+"/12")]);
  $("gridResults").replaceChildren(resultTable(["Grid","ΔU (meV)","Fixed","Geometric","Active"],rows));
  $("maskNote").textContent="ΔU is the dense disk minus annulus mean at z = 0 Å. Counts show sign agreement in 12 runs. "+
    (i?"The chart retains the original center for comparison.":"Moving to the stored grid changes ΔU from +3.41 to +2.48 meV.")+
    (s.score.reference[i]*s.file.reference[i]<0?" At this offset even the dense reference changes sign between grids.":"");
}


// A separate noise cohort; never pool with the regional comparison above.
function drawReuse(seconds,region){
  const row=DATA.study.reuse.summary[seconds];
  $("reuseResult").hidden=!row || region!=="ring";
  if($("reuseResult").hidden)return;
  const names={targeted:"Geometric",active:"Live active",reused:"Reused active sites"};
  const rows=Object.entries(names).map(([key,name])=>{
    const g=row.groups[key];
    return [name,g.sign+"/12",signed(g.gap),g.abs_error.toFixed(2),g.near_contrast.toFixed(3),g.passes+"/12"];
  });
  $("reuseTable").replaceChildren(resultTable(["Repeat at "+seconds+" s","Sign agrees","Mean gap (meV)",
    "Mean |error| (meV)","Contrast RMSE (meV)","Map passes"],rows));
  const interval=row.paired_abs_error;
  $("reuseConclusion").textContent="Paired change in absolute gap error, live minus reused: "+
    signed(interval.mean)+" meV (95% t interval "+formatCI(interval.mean_ci95,signed)+" meV). "+
    "These repeats show no clear gain from replanning. They do not establish equivalence.";
}
