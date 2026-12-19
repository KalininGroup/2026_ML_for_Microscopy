// ===== Assistant: offline, rule-based. Commands first, then known questions, then a search of the manual. =====
// ---------- chat surface ----------
function rich(el,text){for(const para of String(text).split(/\n\n+/)){const lines=para.split('\n'),bul=lines.every(l=>/^• /.test(l));const box=document.createElement(bul?'ul':'p');
 for(const[li,l]of lines.entries()){const tgt=bul?box.appendChild(document.createElement('li')):box;if(!bul&&li)tgt.append(document.createElement('br'));
  String(bul?l.slice(2):l).split('**').forEach((s,i)=>{if(!s)return;if(i%2){const b=document.createElement('b');b.textContent=s;tgt.append(b)}else tgt.append(s)})}el.append(box)}}
let sayTap=null;                                             // set while a Claude tool runs: the app's own messages go to Claude too
function say(text,o={}){const m=document.createElement('div');m.className='msg'+(sayTap?' sys':o.me?' me':'');if(sayTap)sayTap.push(text);rich(m,text);
 if(o.acts&&o.acts.length){const a=document.createElement('div');a.className='acts';for(const[label,fn]of o.acts){const b=document.createElement('button');b.type='button';b.textContent=label;b.onclick=fn;a.append(b)}m.append(a)}
 $('log').append(m);$('log').scrollTop=1e9;return m}
const askBtn=q=>[q,()=>ask(q)];
const manBtn=id=>{const s=MANUAL.find(x=>x.id===id);return['Manual: '+(s?s.t:id),()=>gotoManual(id)]};

// ---------- language helpers ----------
const STOP=new Set('a an the is are was were be been to of in on at for and or i me my you your it its this that these do does did can could would should will how what why which when where who please with by from about tell show give me us we there here so if any some just'.split(' '));
const normT=s=>' '+s.toLowerCase().replace(/α/g,' alpha ').replace(/β/g,' beta ').replace(/[−–—]/g,'-').replace(/[’`]/g,"'").replace(/[^a-z0-9{}\[\].+\-'° ]/g,' ').replace(/\s+/g,' ').trim()+' ';
const stem=w=>w.length>4?w.replace(/(ing|ed|es|s)$/,''):w;
const toks=s=>normT(s).replace(/[{}\[\]'°]/g,' ').split(' ').filter(w=>w&&!STOP.has(w)&&!/^[+\-.]+$/.test(w)).map(stem);
const num=s=>{const m=String(s).replace(/\s+/g,'').match(/[+-]?\d*\.?\d+/);return m?parseFloat(m[0]):NaN};

// ---------- context answers ----------
const need=()=>cur?null:'Open a pattern or pick one of the examples first.';
function summary(){if(cur&&cur.q.axes)return summaryAxes();const q=cur.q,n=cur.meta.name||'This pattern';
 if(!q.ok)return say(`**${n}:** ${reason(q)}`,{acts:[askBtn('Why was it rejected?'),manBtn('rejected')]});
 if(q.mis<TARGET)return say(`**${n}:** aligned. The pole is ${q.mis.toFixed(2)}° from the beam, inside the 0.15° target. No tilt needed.`);
 const v=advice(),rec=isFinite(cur.meta.alpha)?` Recorded stage tilt: α ${fs(cur.meta.alpha)}°, β ${fs(cur.meta.beta)}°.`:'';
 say(`**${n}:** the pole is ${fa(q.mis)} from the beam. Tilt **α ${f1(v.a)}** and **β ${f1(v.b)}**. Match ${q.ncc.toFixed(2)}.${rec}`,{acts:[askBtn('How sure are you?'),askBtn('Why is β provisional?')]})}
function aTilt(){if(need())return need();const q=cur.q;if(!q.ok)return reason(q);if(q.mis<TARGET)return q.axes?`You are there: ${zl(q.t)} is within 0.15° of the beam, so no tilt is needed.`:'You are there. The orange and cyan crosses overlap: the pole is within 0.15° of the beam, so no tilt is needed.';
 const v=advice(),pm=k=>isFinite(q[k])?` (± ${q[k].toFixed(2)}°)`:'';let t=(q.axes?`To bring ${zl(q.t)} onto the beam (${fa(q.mis)} away), tilt `:'Tilt ')+`**α ${f1(v.a)}**${pm('ea')} and **β ${f1(v.b)}**${pm('eb')}. The orange cross should then move onto the cyan one. Record a new pattern and check again.`;
 if(mode==='P')return{t:t+(P&&!P.learned&&Math.abs(q.st.b)>.5?'\n\nThe β part is limited to 0.5° until I have seen how far β really moves.':''),acts:[['Take this move',()=>suggested()]]};
 return{t:t+'\n\nβ is provisional on this stage: if you are unsure, make the β part a small test move of about 0.5° first.',acts:[askBtn('How sure are you?')]}}
function aSure(){if(need())return need();const q=cur.q;if(q.axes)return aSureAxes();if(!q.ok)return`I am not sure enough to give a tilt. The match is ${q.ncc.toFixed(2)} (limit 0.35, or 0.5 without a clear lead) and the lead is ${q.lead.toFixed(2)}×. ${reason(q)}`;
 const near=BENCH.filter(b=>b[1]!==null&&Math.abs(b[0]-q.mis)<1).map(b=>b[1]);
 return{t:`Match score **${q.ncc.toFixed(2)}** (trusted above 0.5) and a lead of **${q.lead.toFixed(2)}×** over the best tilt elsewhere.\n\nThe uncertainty is ± ${q.er.toFixed(2)}° in total:\n• fit repeatability ± ${Math.hypot(...q.jk).toFixed(3)}°, from refitting with each sixth of the pattern left out\n• systematic ${SYS(q.mis).toFixed(3)}° at ${fa(q.mis)} from the axis`+(near.length?`\n\nOn simulated patterns of known tilt at a similar distance the error was ${Math.min(...near).toFixed(3)}–${Math.max(...near).toFixed(3)}°.`:'')+`\n\nThe stage itself (backlash, β calibration) adds to this.`,acts:[manBtn('uncertainty'),manBtn('accuracy')]}}
function aReject(){if(need())return need();const q=cur.q;if(q.ok&&q.axes)return`This pattern is accepted (match ${q.score.toFixed(2)}). Patterns are rejected when the HAADF detector shadows them, when the bands are too weak, or when two different orientations fit almost equally well.`;if(q.ok)return`This pattern is accepted (match ${q.ncc.toFixed(2)}). Patterns are rejected when the HAADF detector shadows them, when the bands are too weak, or when the pole lies beyond the ±${S.tmax}° search range.`;
 return{t:reason(q)+(q.sh?'\n\nYou can see it in the raw image: the light stops sharply just outside the bright disc.':''),acts:[q.sh?['Show the raw image',()=>{setView('clean',false);say('Showing the raw image.')}]:manBtn('rejected')]}}
function aBands(t){if(cur&&cur.q.axes&&!/\b(002|200)\b/.test(t))return aBandsAxes();const fam=(t.match(/\{?\s*(111|220|004|113|002|200|400)\s*\}?/)||[])[1];
 const W=b=>{const f=FAM.find(x=>x.n===b);return f?(2*f.w*1e3).toFixed(1)+' mrad':''};
 const one={111:`**{111}** (blue) is the narrowest strong band, ${W('{111}')} wide. Two {111} bands, (11̄1) and (11̄1̄), cross at [110].`,220:`**{220}** (yellow) runs through [110] along the (22̄0) planes, ${W('{220}')} wide.`,
  '004':`**{004}** (green) runs through [110] along the (004) planes, ${W('{004}')} wide.`,113:`**{113}** (violet): (11̄3) and (11̄3̄), ${W('{113}')} wide.`,
  '002':'**{002}** is not drawn. In GaAs the Ga and As atoms scatter it in opposite phase, so it is almost extinct. It grows with the Al content and is the main visible difference of AlGaAs.'};
 one['200']=one['002'];one['400']=one['004'];
 if(fam&&one[fam])return{t:one[fam],acts:[manBtn('bands')]};
 return{t:'The coloured lines are the edges of the strongest Kikuchi bands that contain [110]:\n'+FAM.map(b=>`• ${b.n} ${({'{111}':'blue','{220}':'yellow','{004}':'green','{113}':'violet'})[b.n]}, ${(2*b.w*1e3).toFixed(1)} mrad wide`).join('\n')+'\n\nThey all cross at the [110] pole. Their width is fixed by the crystal, so if they run parallel to the bands but miss the edges, the camera scale is off.',acts:[manBtn('bands')]}}
function aState(){if(need())return need();const q=cur.q;if(!q.ok)return'I cannot tell: this pattern has no trusted answer. '+reason(q);if(q.axes)return q.mis<TARGET?`Yes. ${zl(q.t)} is ${q.mis.toFixed(2)}° from the beam, inside the 0.15° target.`:`Not yet. ${zl(q.t)} is ${fa(q.mis)} from the beam; the target is 0.15°.`;return q.mis<TARGET?`Yes. The pole is ${q.mis.toFixed(2)}° from the beam, inside the 0.15° target.`:`Not yet. The pole is ${fa(q.mis)} from the beam; the target is 0.15°.`}
function aSources(){const X=typeof SOURCES!=='undefined'?SOURCES:null;if(!X)return{t:'This page does not record which pipeline files it was built from.',acts:[manBtn('files')]};
 return{t:`This page was built on ${X.built} from these pipeline files:\n\n• master pattern: **${X.masters}** (${X.master_key}, checksum ${X.master_sha256})\n• neural network: **${X.network}** (checksum ${X.network_sha256})\n• accuracy figures measured on: **${X.test_patterns}**\n${X.axes_patches?`• all-zone-axes model: **${X.axes_patches}** and **${X.axes_network}** (checksums ${X.axes_patches_sha256}, ${X.axes_network_sha256}), tested on **${X.axes_test_patterns}**\n`:''}• instrument defaults: scale ${X.instrument.scale}, beam radius ${X.instrument.probe} px, camera rotation ${X.instrument.phi}°, α direction ${X.instrument.arot}°, α scale ${X.instrument.asc}\n\nTo use other files, name them in gui/sources.json and run python gui/build.py.`,acts:[manBtn('files')]}}
function aNet(){if(cur&&cur.q.axes)return aNetAxes();const intro='The neural network of the notebook runs here too. It reads the pole from the pattern in about 0.1 s without a search, and gives its own uncertainty (violet dashed ring).';
 if(!cur||!cur.q.net)return{t:intro,acts:[manBtn('network')]};const q=cur.q,n=q.net,sg=Math.hypot(n.sx,n.sy);
 const now=sg>.5?`On this pattern it is unsure (± ${sg.toFixed(1)}°), so only the dictionary fit counts.`:q.ok?`On this pattern its guess is ${netGap(q).toFixed(2)}° from the fitted pole, with an uncertainty of ± ${sg.toFixed(2)}°: the two methods ${netGap(q)<2*sg+.1?'agree':'differ more than expected; trust the fit, whose match score is '+q.ncc.toFixed(2)}.`:`The fit found no trusted answer; the network puts the pole ${fa(Math.hypot(n.dx,n.dy))} away (± ${sg.toFixed(2)}°).`;
 return{t:intro+'\n\n'+now+`\n\nSearch method now: **${METHOD==='net'?'network first, then a local fit':'full dictionary search, checked by the network'}**.`,acts:[manBtn('network')]}}
const fromMan=id=>()=>{const s=MANUAL.find(x=>x.id===id);return{t:s.s,acts:[manBtn(id)]}};


// ---------- answers for the all-zone-axes model ----------
const AXB={n:56,acc:53,wrong:0,med:.023,max:.177,cnn:1.4};      // bench on the notebook's 56 held-out abTEM patterns (gui/net/bench_axes.py)
const zl=p=>`${zname(p.axis)} ${zfam(p.axis)}`;
const reachList=(q,n=6)=>q.plans.filter(p=>p.reachable).slice(0,n).map(p=>`• ${zl(p)}: ${fa(p.angle)} away, tilt α ${f1(p.da)}, β ${f1(p.db)}`).join('\n');
const orientBtn=['Show the orientation',()=>tab('O')];
function summaryAxes(){const q=cur.q,n=cur.meta.name||'This pattern';
 if(!q.ok)return say(`**${n}:** ${reasonAxes(q)}`,{acts:[askBtn('Why was it rejected?'),manBtn('rejected')]});
 if(q.mis<TARGET)return say(`**${n}:** aligned. ${zl(q.t)} is ${q.mis.toFixed(2)}° from the beam, inside the 0.15° target.`,{acts:[orientBtn]});
 const v=advice(),k=q.plans.filter(p=>p.reachable).length;
 say(`**${n}:** ${alignText(q)} Tilt **α ${f1(v.a)}** and **β ${f1(v.b)}**. ${k} zone ${k===1?'axis is':'axes are'} within the holder limits. Match ${q.score.toFixed(2)}.`,{acts:[askBtn('Which zone axes can I reach?'),askBtn('How sure are you?'),orientBtn]})}
function aAlignable(){if(need())return need();const q=cur.q;
 if(!q.axes)return{t:`The [110] model only looks for the [110] pole within ±${S.tmax}°. ${q.ok?`Here it found it ${fa(q.mis)} away, so yes, [110] is alignable.`:'It found no trusted [110] pole here.'} The all-zone-axes model reads the full orientation and checks every zone axis against the holder limits.`,acts:[['Use all zone axes',()=>setModel('axes')]]};
 if(!q.ok)return{t:`I cannot tell yet: ${reasonAxes(q)}`,acts:[manBtn('alignable')]};
 if(q.mis<TARGET)return{t:`Yes, and it is already aligned: ${zl(q.t)} is ${q.mis.toFixed(2)}° from the beam.`,acts:[orientBtn]};
 const lim=`±${S.alim}° α and ±${S.blim}° β`;
 if(!q.anyReach)return{t:`**No.** None of the zone axes of the 10 families listed in the manual can be reached within the holder limits (${lim}). The nearest, ${zl(q.near)}, is ${fa(q.near.angle)} away. Check the limits in Instrument settings.`,acts:[manBtn('alignable')]};
 const t=q.t,k=q.plans.filter(p=>p.reachable).length;
 return{t:`**Yes.** ${sameAx(t.axis,q.near.axis)?'The nearest zone axis':'The target'} is ${zl(t)}, ${fa(t.angle)} away: tilt **α ${f1(t.da)}**, **β ${f1(t.db)}**, which puts the stage at α ${fs(t.alpha,1)}°, β ${fs(t.beta,1)}°.\n\n${k} zone ${k===1?'axis is':'axes are'} within ${lim}. The closest:\n${reachList(q,5)}\n\nSay "target <112>" or "align to [1 2 3]" to aim for another one.`,acts:[orientBtn,manBtn('alignable')]}}
function aReach(){if(need())return need();const q=cur.q;if(!q.axes)return{t:'The [110] model only knows [110]. Switch to the all-zone-axes model to list every zone axis within reach.',acts:[['Use all zone axes',()=>setModel('axes')]]};
 if(!q.ok)return reasonAxes(q);const k=q.plans.filter(p=>p.reachable).length;if(!k)return`None within the holder limits (±${S.alim}° / ±${S.blim}°). The nearest is ${zl(q.near)}, ${fa(q.near.angle)} away.`;
 return{t:`${k} zone ${k===1?'axis is':'axes are'} within the holder limits (±${S.alim}° / ±${S.blim}°), closest first:\n${reachList(q,8)}${k>8?`\n\n… and ${k-8} more in the Orientation view.`:''}`,acts:[['Show them on the stage map',()=>tab('O')]]}}
function aOrient(){if(need())return need();const q=cur.q;if(!q.axes)return{t:'The orientation view needs the all-zone-axes model.',acts:[['Use all zone axes',()=>setModel('axes')]]};if(!q.ok)return reasonAxes(q);
 const e=ORI.euler(q.G),b=q.G[2].map(v=>v.toFixed(3)).join(' ');
 return{t:`Crystal orientation (Bunge Euler angles): φ₁ ${e[0].toFixed(2)}°, Φ ${e[1].toFixed(2)}°, φ₂ ${e[2].toFixed(2)}°.\n\nThe beam runs along the crystal direction [${b}]. The nearest zone axis is ${zl(q.near)}, ${fa(q.near.angle)} away.`,acts:[orientBtn,['Fly through to the target',()=>{tab('O').then(()=>vFly())}]]}}
function aSureAxes(){const q=cur.q;if(!q.ok)return`I am not sure enough to give a tilt: ${reasonAxes(q)}`;
 const lead=isFinite(q.lead)?`a lead of **${q.lead.toFixed(2)}×** over the best different orientation`:'it was found by following the last stage move (tracking)';
 let t=`Match score **${q.score.toFixed(2)}** (trusted above 0.6, or above 0.45 with a lead over 1.08×), and ${lead}. Found by: ${q.method}.`;
 if(isFinite(q.ea))t+=`\n\nUncertainty: α ± ${q.ea.toFixed(2)}°, β ± ${q.eb.toFixed(2)}°. It is the spread of four refits, each leaving out one quarter of the pattern, plus 0.03° for the α readout. Estimated orientation error ${q.est.toFixed(3)}°.`;
 else t+='\n\nThe practice microscope skips the leave-one-quarter-out refits to stay fast, so no ± is given here.';
 t+=`\n\nOn the notebook's ${AXB.n} held-out simulated patterns around 7 zone-axis families: ${AXB.acc} accepted, ${AXB.wrong} wrong, beam-direction error median ${AXB.med}° and at most ${AXB.max}°. The stage itself (backlash, β calibration) adds to this.`;
 return{t,acts:[manBtn('uncertainty'),manBtn('accuracy')]}}
function aBandsAxes(){return{t:'Five band families are drawn, each in one colour: **{111}** blue, **{220}** yellow, **{004}** green, **{113}** violet and **{224}** orange. Each pair of lines marks the two edges of one band; the label sits at its centre. Red dots are zone-axis poles, where bands cross. The Orientation view lists every band in the pattern with its distance from the beam and half-width.',acts:[['Show the band list',()=>tab('O')],manBtn('bands')]}}
function aNetAxes(){const q=cur.q,c=cnnInfo(q);let t='The all-zone-axes model has its own network (cnn_all_orientations.pt): it reads the pattern in rings around the beam and names the most likely of 275 beam directions, 2.5° apart. Its top guesses narrow the dictionary search; the fit then refines the answer.';
 if(c)t+=`\n\nOn this pattern its best guess is ${c.a.toFixed(1)}° from the fitted beam direction (probability ${c.prob.toFixed(2)}).${q.method==='full search'?' The narrowed search was not trusted, so the full search over all 9794 directions was run.':''}`;
 return{t:t+`\n\nOn the test patterns the network alone is ${AXB.cnn}° off in the median; after the fit the error is ${AXB.med}°.`,acts:[manBtn('network')]}}
function aTargetCmd(t){const m=t.match(/(\[\s*-?\d\s*-?\d\s*-?\d\s*\]|\b-?\d ?-?\d ?-?\d\b)/);if(!m)return;
 if(!cur||!cur.q.axes)return{t:'Choosing a zone axis needs the all-zone-axes model.',acts:[['Use all zone axes',()=>setModel('axes')]]};
 if(!cur.q.ok)return'I need a trusted pattern first: '+reasonAxes(cur.q);
 const p=targetByName(m[1].replace(/(\d)(?=\d)/g,'$1 '));if(!p)return`There is no zone axis ${m[1]} in the list for this pattern. The list covers the 10 families <001>, <011>, <111>, <112>, <012>, <013>, <122>, <113>, <123> and <133>.`;
 setTargetAxis(p.axis);const q=cur.q;return`Target set to ${zl(q.t)}, ${fa(q.t.angle)} away: tilt α ${f1(q.t.da)}, β ${f1(q.t.db)}.${q.t.reachable?'':' It is outside the holder limits, so it cannot be reached from here.'}`}

// ---------- commands: precise patterns that do something ----------
const KEYS=[[/alpha (direction|axis|angle)|arot/,'arot'],[/alpha scale|asc\b/,'asc'],[/rotation|\bphi\b/,'phi'],[/radius|disc|disk|probe/,'probe'],[/search range|range|tmax/,'tmax'],[/scale|pixel size|camera length|calibration/,'scale']];
const CMDS=[
 [/^ (hi|hello|hey|good (morning|afternoon|evening)|greetings)\b/,()=>({t:'Hello. Ask me which way to tilt, load an example, or type **help** to see what I can do.',acts:[askBtn('Which way do I tilt?'),askBtn('help')]})],
 [/^ (thanks|thank you|thx|great|perfect|cool|nice|ok|okay)( you| a lot| very much)? $/,()=>'You are welcome.'],
 [/\b(help|what can you do|what can i (ask|say|type|do)|what (should|can) i ask|commands|what do you (know|do)|how do i use you)\b/,()=>({t:'I run in this browser without internet or an AI model. I answer from your current result and from the manual, and I can operate the app:\n• **Questions:** is this alignable? · which zone axes can I reach? · which way do I tilt? · how sure are you? · why was it rejected? · what are the coloured lines? · how does it work?\n• **Zone axes:** target <112> · align to [1 2 3] · target the nearest · show the orientation · fly through · what are the Euler angles?\n• **Model:** use all zone axes · use the [110] model\n• **Patterns:** load example 3 · show the aligned example · open my pattern\n• **View:** hide bands · show rings · show the raw image · hide the network guess\n• **Neural network:** what does the network say? · use network first · use the full search\n• **Practice:** go to practice · random sample · move alpha by +0.5 · take the suggested move · auto align\n• **Settings:** set camera rotation to 171.7 · find the camera rotation · reset settings\n• **Export:** save the report · copy the result\n• **Look:** dark mode · light mode\n\nOutside this app (the weather, other materials, other microscope alignments, materials properties) I say so instead of guessing. When a question is vague I offer the closest matches.',acts:[manBtn('assistant')]})],
 [/\b(dark|light) (mode|theme)\b|\b(switch|change|toggle) (the )?(theme|mode|colou?rs?)\b|\b(make it|go|use|turn on|switch to) (dark|light)\b/,s=>{const m=s.match(/\b(dark|light)\b/);const t=setTheme(m?m[1]:null);return`Switched to the ${t} theme. The switch at the top right changes it back; the choice is remembered in this browser.`}],
 [/\b(use|switch|change|go|select|turn on|load)\b.*\b(all.?zone.?ax[ie]s|all zones?|any zone|every zone|full orientation|orientation model|new model)\b/,async()=>{await setModel('axes');return'Model: all zone axes. I now read the full crystal orientation and check every zone axis against the holder limits.'}],
 [/\b(use|switch|change|go|back|select|load)\b.*(\[?110\]? ?(only|model)|old model|original model)/,async()=>{await setModel('110');return'Model: [110] only, the dictionary fit of the [110] notebook.'}],
 [/\b(target|aim|align|tilt|go|switch|change|move|set|choose|pick|select|bring)\b.*\b(nearest|closest)\b.*\b(zone|axis|axes|reachable)\b|\b(target|aim for)\b.*\b(nearest|closest)\b/,()=>{if(!cur||!cur.q.axes||!cur.q.ok)return;AX.fam=null;const q=cur.q;pickTarget(q);trail=[];show();if(mode==='O')renderOrient();if(mode==='P'&&P&&P.axes){P.fam=ORI.famKey(q.t.axis);syncPracticeTarget()}return`Target: the nearest reachable zone axis, ${zl(q.t)}, ${fa(q.t.angle)} away.`}],
 [/\b(target|aim (for|at)|align (to|on|with)|tilt (to|onto)|go to|switch (the )?target|choose|pick|select|bring)\b.*(\[\s*-?\d\s*-?\d\s*-?\d\s*\]|\b-?\d ?-?\d ?-?\d\b)/,t=>/rotation|scale|radius|direction|example|step/.test(t)?undefined:aTargetCmd(t)],
 [/\bfly (through|to|me)\b|\bfly\b.*\b(target|zone|axis)\b/,async()=>{if(!cur||!cur.q.axes||!cur.q.ok)return'The fly-through needs a trusted pattern in the all-zone-axes model.';await tab('O');vFly();return'Flying from the current orientation to the target zone axis.'}],
 [/\b(look|view|show)\b.*\b(along|down) the beam\b/,async()=>{await tab('O');$('oAlong').click();return'Looking along the electron beam.'}],
 [/\b(go|switch|take me|open|show|view|display|see)\b.*\b(orientation|crystal|euler|atoms?|3d|inverse pole|ipf|stage map|band list|lattice)\b/,async()=>{if(!cur||!cur.q.axes)return{t:'The orientation view needs the all-zone-axes model.',acts:[['Use all zone axes',()=>setModel('axes')]]};await tab('O');return null}],
 [/\b(random|any|arbitrary)\b.*\b(sample|orientation)\b.*\b(practi[cs]e|sample)?/,()=>{if(MODEL!=='axes')return;$('pSample').value='any';if(mode!=='P')tab('P');else fresh();return'The practice microscope now loads randomly oriented samples.'}],
 [/\b(next|following) (example|pattern)\b/,()=>{example((ex+1)%DATA.ex.length);return null}],
 [/\b(previous|prior|last) (example|pattern)\b/,()=>{example((ex+DATA.ex.length-1)%DATA.ex.length);return null}],
 [/\bexample (number )?#?([1-9])\b|\b(first|second|third|fourth|fifth|sixth|seventh) example\b/,t=>{const w=['first','second','third','fourth','fifth','sixth','seventh'],m=t.match(/example (number )?#?([1-9])/),i=m?+m[2]-1:w.findIndex(x=>t.includes(x+' example'));if(i<0||i>=DATA.ex.length)return`There are ${DATA.ex.length} examples, numbered 1 to ${DATA.ex.length}.`;example(i);return null}],
 [/\b(load|show|open|use|try|see|pick)\b.*\b(aligned|on.axis|haadf|shadow|detector|far|farthest|furthest)\b/,t=>{const i=/aligned|on.axis/.test(t)?5:/haadf|shadow|detector/.test(t)?6:4;example(i);return null}],
 [/\b(open|upload|load|choose|select|analy[sz]e|read)\b.*\b(my|own|a|new|another)\b.*\b(file|pattern|image|tiff?|png|jpe?g|picture)\b|\bupload\b/,()=>{openPicker();return{t:'Choose a FluCam image. Uncompressed TIFF, PNG or JPEG. You can also drop it onto the pattern view.',acts:[['Choose a file',openPicker]]}}],
 [/\b(show|hide|turn on|turn off|switch on|switch off|enable|disable|toggle|remove|display)\b.*\b(band|bands|line|lines|label|labels|ring|rings|grid|circles?|clean(ed)?|raw|original|unprocessed|network|neural|guess|poles?|red dots?)\b/,t=>{if(/\bfirst\b/.test(t))return;
  const off=/\b(hide|turn off|switch off|disable|remove)\b/.test(t),on=!off&&!/toggle/.test(t)?true:off?false:undefined;
  const k=/\b(raw|original|unprocessed)\b/.test(t)?'raw':/\b(poles?|red dots?)\b/.test(t)?'poles':/\bclean/.test(t)?'clean':/\b(network|neural|guess|violet)\b/.test(t)?'net':/\blabel/.test(t)?'labels':/\b(ring|grid|circle)/.test(t)?'rings':'bands';
  if(k==='raw'||k==='clean'){if(cur&&!cur.img)return'Only the cleaned image is stored for this example.';setView('clean',k==='raw'?on===undefined?undefined:!on:on);return V.clean?'Showing the cleaned image.':'Showing the raw image, on a log scale.'}
  if(k==='poles'&&MODEL!=='axes')return'Poles are drawn only in the all-zone-axes model.';setView(k,on);return`${k==='net'?'Network guess':k==='poles'?'Other zone axes':k[0].toUpperCase()+k.slice(1)} ${V[k]?'shown':'hidden'}.`}],
 [/\b(new|another|fresh|different|next) sample\b|\breset (the )?sample\b/,()=>{if(mode!=='P')tab('P');else fresh();return null}],
 [/\b(move|tilt|turn|rotate|change|increase|decrease|nudge)\b.*\b(alpha|beta)\b.*\d/,t=>{if(/direction|scale|setting|range/.test(t))return;
  const mv={a:0,b:0};for(const m of t.matchAll(/\b(alpha|beta)\b(?: (?:by|to|of|axis))?(?: (?:plus|minus))? ?([+-]? ?\d*\.?\d+)/g)){let v=num(m[2]);if(/minus/.test(m[0]))v=-Math.abs(v);mv[m[1][0]]=v}
  if(/\bdecrease\b/.test(t)){mv.a=-Math.abs(mv.a);mv.b=-Math.abs(mv.b)}
  if(!mv.a&&!mv.b)return'Tell me the axis and the size, for example: move alpha by +0.5.';if(Math.abs(mv.a)>5||Math.abs(mv.b)>5)return'That is a large move. In practice I take at most 5° per axis at once.';
  if(mode!=='P')return{t:`I cannot move the real stage. On the microscope, tilt α ${f1(mv.a)} and β ${f1(mv.b)}. Do you want to try it on the practice microscope?`,acts:[['Open practice',()=>tab('P')]]};
  move(mv.a,mv.b);return`Tilting α ${f1(mv.a)}, β ${f1(mv.b)}.`}],
 [/\b(take|do|apply|make|use|follow|perform)\b.*\b(suggest|recommend|advi[cs]e|proposed)/,()=>{if(mode!=='P')return{t:aTilt().t||aTilt(),acts:[['Try it in practice',()=>tab('P')]]};if(!cur.q.ok)return'There is no suggestion: the pole is out of reach. Move back the way you came.';if(cur.q.mis<TARGET)return'Nothing to do: it is aligned.';suggested();return null}],
 [/\bauto.?align|\balign (it|this|the sample|for me|automatically)\b/,()=>{if(autoRun)return'Auto-align is already running.';autoAlign();return null}],
 [/\bstop\b/,()=>{if(autoRun){autoRun=false;return'Stopped.'}return'Nothing is running.'}],
 [/\b(faulty|broken|wrong|bad|fault)\b.*\b(beta|stage)\b|\bbeta\b.*\b(4\.6|too far)\b.*\b(set|make|simulate|use)\b|\b(set|make|simulate|use)\b.*\b(4\.6|too far)\b/,()=>{$('fault').value='4.6';if(mode!=='P')tab('P');else fresh();return'The practice stage now moves β 4.6 times too far. I will make a small β test move first and learn the real gain.'}],
 [/\b(normal|working|fix(ed)?|good)\b.*\b(stage|beta)\b/,()=>{$('fault').value='1';if(mode!=='P')tab('P');else fresh();return'The practice stage now moves β as commanded.'}],
 [/\b(reveal|show)\b.*\btrue\b/,()=>{$('reveal').checked=true;draw();conv();return'The white diamond now shows the true stage position, and the chart shows the true distance as a dashed line.'}],
 [/\bhide\b.*\btrue\b/,()=>{$('reveal').checked=false;draw();conv();return'True position hidden.'}],
 [/\bstep\b.*?(\d*\.?\d+)/,t=>{setStep(num(t.match(/step\b.*?(\d*\.?\d+)/)[1]));return`Step size ${step}°. The pad and the arrow keys now move by ${step}°.`}],
 [/\b(go|switch|take me|open|show|start|launch|let me|i want to|back)\b.*\b(practi[cs]e|simulator|trainer)\b/,()=>{tab('P');return null}],
 [/\b(go|switch|take me|open|show|back)\b.*\b(tilt series|series|batch)\b/,()=>{tab('S');return'This is the tilt series view. Add many files at once, or the examples, to compare with the recorded tilts and calibrate α.'}],
 [/\b(go|switch|take me|back)\b.*\b(analy[sz]e|analysis|main view|reading)\b/,()=>{tab('A');return null}],
 [/\b(go|switch|take me|open|show|read|back)\b.*\b(manual|user guide|documentation|docs|handbook)\b/,t=>{const rest=t.replace(/\b(go|switch|take me|open|show|read|back|to|the|manual|user guide|documentation|docs|handbook|section|on|about|page)\b/g,' '),m=toks(rest).length?searchManual(rest):null,id=m&&m.sc>=1.2?m.s.id:null;gotoManual(id);return id?`Opened the manual at "${m.s.t}".`:'Opened the manual. The sections are listed on the left.'}],
 [/\b(add|analy[sz]e|run)\b.*\b(the |all )?examples\b.*\b(series|batch|table|calibrat)|\badd (the )?examples\b/,()=>{tab('S');seriesExamples();return'Adding the seven examples to the tilt series.'}],
 [/\b(export|download|save)\b.*\b(csv|series|table)\b/,()=>{if(!SER.length)return'The tilt series is empty. Add files or the examples first.';seriesCsv();return'Saved kikuchi_tilt_series.csv.'}],
 [/\bapply\b.*\bcalibration\b/,()=>applyCal()?null:(CAL&&CAL.why)||'There is no calibration yet. Add a tilt series first.'],
 [/\b(find|search|determine|detect|fit)\b.*\brotation\b/,async()=>{if(need())return need();say('Searching all camera rotations on this pattern. This takes several seconds.');const r=await findRotation();return r!==null?`Camera rotation found: ${r}°. The pattern was analysed again.`:'The rotation could not be found from this pattern. Use one with clear bands close to the zone axis.'}],
 [/\b(use|switch to|set|turn on|enable)\b.*\b(network first|network.first|neural network first|ml first|cnn first)\b|\bnetwork first\b/,()=>{setMethod('net');return'Search method: the network first, then a local fit around its guess. The full search is used when the network is unsure.'}],
 [/\b(use|switch to|back to|set)\b.*\b(full (dictionary )?search|full search|dictionary search)\b/,()=>{setMethod('full');return'Search method: the full dictionary search, checked by the network.'}],
 [/\breset\b.*\b(settings?|defaults?)\b|\brestore\b.*\bdefaults?\b/,()=>{resetSettings();return'Settings are back to the defaults of the hackathon data set.'}],
 [/\b(open|show|edit)\b.*\bsettings\b/,()=>{fillSet();$('dlg').showModal();return null}],
 [/\b(current|what are the|list)\b.*\bsettings\b/,()=>Object.keys(DEF).map(k=>`• ${LAB[k]}: ${S[k]}`).join('\n')],
 [/\b(set|change|update|make|use)\b.*\d/,t=>{const k=(KEYS.find(([r])=>r.test(t))||[])[1];if(!k)return;const v=num(t.slice(t.search(/\d|[+-]\d/)-1));if(!setSetting(k,v))return`${v} is not a valid value for ${LAB[k].toLowerCase()}.`;return`${LAB[k]} set to ${S[k]}. The pattern was analysed again.`}],
 [/\b(save|download|export)\b.*\b(report|result|json)\b/,()=>{if(need())return need();saveReport();return'Saved kikuchi_report.json.'}],
 [/\bcopy\b/,async()=>{if(need())return need();return await copyResult()?'Copied: '+resultText():'The browser blocked the clipboard. Here is the text:\n\n'+resultText()}],
 [/\b(re-?analy[sz]e|analy[sz]e (it )?again|redo|run (it )?again|refresh)\b/,()=>{redo();return'Analysing again.'}],
];

// ---------- questions: scored by pattern and keywords ----------
const QS=[
 {re:/which (way|direction)|how (far|much) (do|should|to|must)\b|what (should|do|must) i (do|tilt|move)|next (step|move)|where (do|should) i (tilt|move)|how (do|can) i (get|reach|align)|\btilt (to|by)\b|correction/,kw:'tilt move direction way far correction reach next apply',a:aTilt},
 {re:/\balignable\b|can (it|this|i|the sample|the crystal) be aligned|can i (align|reach)|is (it|this) (possible|reachable)|which zone ax[ie]s (is|am|are) (nearest|closest)|nearest zone|which zone ax(is|es)\b(?! can)/,kw:'alignable align possible reachable nearest zone axis which',a:aAlignable},
 {re:/(which|what|list|all|how many) (other )?zone ax[ie]s|zone ax[ie]s (can|could|are|within|in reach)|reachable|within reach|holder limits?/,kw:'reach reachable list zone axes holder limit',a:aReach},
 {re:/\beuler|orientation (of|is)|what (is the )?orientation|crystal orientation|beam direction|inverse pole|\bipf\b/,kw:'euler orientation crystal beam direction ipf',a:aOrient},
 {re:/am i (aligned|there|done|on)|is (it|this|the sample) (aligned|on axis|on.axis|there|done)|are we (there|aligned)/,kw:'aligned done there',a:aState},
 {re:/how (sure|confident|certain|reliable)|can i trust|uncertain|error bar|\+-|±|plus.?minus|how precise is (this|it|the result)|confidence/,kw:'sure confident trust certain uncertainty reliable precise',a:aSure},
 {re:/why.*(reject|refus|no answer|not trust|fail|no tilt|nothing)|rejected|no trusted|\bhaadf\b|shadow|detector/,kw:'reject refuse fail haadf shadow detector',a:aReject},
 {re:/colou?r(ed)? lines|what are (the )?(lines|bands)|which bands|\{?(111|220|004|113|002|200|400)\}?|kikuchi bands?\b/,kw:'band line colour color width planes',a:aBands},
 {re:/beta.*(provisional|wrong|trust|confirm|unreliable|too far|moves? wrong|differ|validat)|why (is )?(beta )?provisional|what if beta/,kw:'provisional beta wrong confirm',a:()=>({t:'β is taken as perpendicular to α, but its sign and scale are not confirmed on this stage: in the hackathon data the β values recorded in the file names do not follow the movement of the pole (at β = 3.29° it moved about 4.6 times as far as expected).\n\nSo make a first β move of about 0.5°, record a new pattern, and compare the real movement with the one you asked for. Scale later β moves by that factor. The practice microscope trains exactly this.',acts:[['Try the faulty stage',()=>{$('fault').value='4.6';tab('P')}],manBtn('result')]})},
 {re:/\bgaas\b|algaas|alumin|composition|which (crystal|material)|\bx ?= ?0\.3/,kw:'gaas algaas aluminium aluminum composition crystal material',a:()=>({t:'Both give the same tilt. The lattice parameter changes by only 0.04 % at x = 0.3, so the bands keep their width. Aluminium mainly strengthens the weak {002} band. The fitted tilt changed by less than 0.01° between the GaAs and AlGaAs master patterns on the measured data, and simulated AlGaAs patterns are found as accurately as GaAs ones.',acts:[manBtn('bands')]})},
 {re:/match score|what is (the )?(match|score|lead)|correlation|\bncc\b|\blead\b/,kw:'match score correlation lead',a:fromMan('score')},
 {re:/zone axis|what is (a |the )?pole|why (align|on.axis)|\[110\]|on.axis/,kw:'zone axis pole',a:()=>({t:'A **zone axis** is a crystal direction shared by several sets of lattice planes, such as [110], [001] or [112]. With the beam along it, the atom columns line up, which high-resolution STEM needs. In the Kikuchi pattern, the bands of all those planes cross at one point, the **pole**. Aligning means tilting until the pole (orange cross) sits on the beam (cyan cross).\n\nThe all-zone-axes model finds every zone axis of 10 families and tells you which ones the holder can reach; the [110] model looks for [110] only.',acts:[askBtn('Is this alignable?'),manBtn('glossary')]})},
 {re:/what is (a )?kikuchi|kikuchi (pattern|line)s? (are|is|mean)|where do .*kikuchi/,kw:'kikuchi',a:()=>({t:'Kikuchi bands come from electrons that first scatter diffusely in the crystal and then Bragg-diffract on lattice planes. Each band is centred on the trace of its planes and is twice the Bragg angle wide. Because they are fixed to the crystal, they move when you tilt it, which is what makes them a precise guide for alignment.',acts:[manBtn('bands')]})},
 {re:/how accurate|accuracy|benchmark|tested|validat|how good is (it|the method|this app)|error (in|on) (test|simulat)/,kw:'accuracy accurate benchmark test validation',a:fromMan('accuracy')},
 {re:/(which|what) (pipeline |model |network |data |npz |weights? )?files?\b(?! (formats?|types?|can|do|should|size))|(which|what) (version|weights|master( pattern)?)\b|built (from|with|on)|\bv2\b|pipeline files?|\.npz\b|\.pt\b|sources\.json/,kw:'files version weights master network built sources v2 pipeline npz pt',a:aSources},
 {re:/neural|network|\bcnn\b|machine learning|\bml\b|deep learning|violet|second opinion/,kw:'neural network cnn machine learning ml model guess violet',a:aNet},
 {re:/how does (it|this|the app|the analysis|the method) work|algorithm|\bmethod\b|dictionary|master pattern|abtem|multislice|notebook|atomsk|orix/,kw:'method algorithm dictionary simulation master neural network notebook pipeline',a:fromMan('method')},
 {re:/camera rotation|what is (the )?rotation/,kw:'rotation camera',a:()=>({t:`The camera rotation (now ${S.phi}°) is the angle between the camera image and the crystal frame of the simulation. It stays the same while the camera setup is unchanged. If the drawn bands cross the image at the wrong angle, say "find the camera rotation" with a clear pattern close to the axis.`,acts:[manBtn('settings')]})},
 {re:/calibrat|alpha (direction|scale|axis)|tilt series|series/,kw:'calibration calibrate series alpha direction scale',a:fromMan('series')},
 {re:/practi[cs]e|simulator|train(ing)?\b|learn to align|digital twin/,kw:'practice simulator train learn',a:()=>({...fromMan('practice')(),acts:[['Open practice',()=>tab('P')],manBtn('practice')]})},
 {re:/backlash|closed.?loop/,kw:'backlash loop',a:()=>({t:'Backlash is motion lost when a stage axis reverses direction. The closed-loop test in the notebook simulates a stage with 0.05° random error and 0.15° backlash, measures one pattern, tilts, and repeats until the pole is within 0.15°. The practice microscope here adds about 0.03° of random error per move.',acts:[manBtn('practice')]})},
 {re:/\bsign\b|positive|negative|convention|which (way|direction) is (plus|positive)|plus means/,kw:'sign positive negative convention',a:()=>({t:'The numbers are the tilts to **apply**: add them to the current α and β readings. A positive α means increase the α reading. In the compass, α runs across and β up, the orange dot is the pole and the arrow is the move.',acts:[manBtn('result')]})},
 {re:/\bformat|\btiff?\b|\bpng\b|jpe?g|file (type|size)|privacy|private|internet|offline|upload/,kw:'format file tiff png jpeg privacy offline internet',a:fromMan('files')},
 {re:/\blimit|caveat|assum|weakness|drawback/,kw:'limit caveat assumption',a:fromMan('limits')},
 {re:/settings|scale|pixel|disc radius|camera length/,kw:'settings scale pixel radius',a:fromMan('settings')},
 {re:/lattice (constant|parameter|spacing)|unit cell (size|length)|\bd.?spacing/,kw:'lattice constant parameter cell',a:()=>({t:`GaAs has a cubic lattice constant of **a = ${(ORI.LATTICE*10).toFixed(4)} Å** (${ORI.LATTICE} nm), zinc-blende structure. All simulations, the band widths and the 3D view use it. Al₀.₃Ga₀.₇As is only about 0.04 % larger, which changes no tilt measurably.`,acts:[manBtn('bands')]})},
 {re:/\b(what is|what are|explain|how does|how do|tell me about|describe)\b.*\b(diffraction|bragg)\b|\bdiffraction\b.*\b(work|mean|is)\b/,kw:'diffraction bragg',a:()=>({t:'In short: electrons behave as waves. In a crystal, they reflect strongly from a set of lattice planes only at one angle, the **Bragg angle**, which depends on the plane spacing. Some electrons first scatter in all directions, then Bragg-reflect on the way out; they form the **Kikuchi bands**, one for each set of planes, fixed to the crystal. Tilting the crystal moves the bands, and where several bands cross is a **zone axis**, the direction this app helps you put on the beam.',acts:[askBtn('What is a Kikuchi pattern?'),manBtn('glossary')]})},
 {re:/who (made|built|wrote)|what is this (app|tool|page)|about (this|the) (app|tool)/,kw:'app tool about',a:()=>({t:'This is the Zone Axis Navigator, made for challenge 1.28 of the Machine Learning for Microscopy Hackathon 2026: find the tilt to a zone axis of AlGaAs/GaAs from one Kikuchi pattern. It runs both notebooks entirely in the browser: the all-zone-axes model (full crystal orientation, every zone axis within reach) and the original [110] dictionary fit.',acts:[manBtn('method')]})},
 {re:/are you (an? )?(ai|bot|human|real|chatgpt|claude|llm)|what are you/,kw:'ai bot',a:()=>({t:'I am the offline assistant: scripted, running in this browser without internet or an AI model. I match your words to known questions and commands, read the current result, and search the manual. For free conversation, switch to the Claude agent above (it needs an API key and internet).',acts:[['Set up Claude',()=>openAgentDlg()]]})},
];

// Short names and labels for the questions: "Did you mean" buttons and the self-test (assistant_cases.js) use them.
[['tilt','Which way do I tilt?'],['alignable','Is this alignable?'],['reach','Which zone axes can I reach?'],['orient','What is the crystal orientation?'],['state','Am I aligned?'],['sure','How sure are you?'],['reject','Why was it rejected?'],['bands','What are the coloured lines?'],['beta','Why is β provisional?'],['material','Does GaAs or AlGaAs matter?'],['score','What is the match score?'],['zoneaxis','What is a zone axis?'],['kikuchi','What is a Kikuchi pattern?'],['accuracy','How accurate is it?'],['files','Which files is this built from?'],['network','What does the network say?'],['method','How does it work?'],['rotation','What is the camera rotation?'],['series','How does calibration work?'],['practice','What is the practice microscope?'],['backlash','What is backlash?'],['sign','What do the signs of the tilt mean?'],['formats','Which file formats work?'],['limits','What are the limits?'],['settings','What are the instrument settings?'],['lattice','What is the lattice constant?'],['diffraction','How does diffraction work?'],['about','What is this app?'],['whoami','Are you an AI?']].forEach(([id,q],i)=>{if(QS[i]){QS[i].id=id;QS[i].q=q}});
if(QS.length!==29||QS.some(q=>!q.id))console.warn('assistant: question labels out of step with QS');

// ---------- outside this app: answer honestly instead of guessing ----------
const NEAR=[
 {id:'property',re:/\b(band ?gap|bandgap|mobility|conductiv\w*|resistiv\w*|photolumin\w*|optical|refractive|melting|density|doping|dopants?|effective mass|dielectric|piezo\w*)\b/,a:()=>({t:'That is a materials property, and this app does not cover it. It only reads the **orientation** of the crystal from its Kikuchi pattern and works out the stage tilt to a zone axis. For electronic or optical properties of GaAs and AlGaAs, see a semiconductor reference.',acts:[askBtn('help')]})},
 {id:'microscope',re:/\b(condenser|apertures?|stigmat\w*|astigmat\w*|electron gun|gun (tilt|shift|alignment)|eucentric|coma|pivot points?|rotation cent(er|re)|wobbler|high tension|spot size|beam shift|objective lens|aberration|corrector|monochromator|bake ?out|cold trap)\b/,a:()=>({t:'This app only does one alignment step: tilting the **sample stage** so a zone axis lies on the beam. Gun, condenser, aperture, stigmator, pivot-point and corrector alignments are done with the microscope\'s own procedures; follow your instrument manual or facility staff.',acts:[askBtn('Which way do I tilt?'),manBtn('start')]})},
 {id:'cost',re:/\b(cost|costs|price|pricing|pay|paid|payment|free|billing|billed|charge[sd]?|subscription|tokens?)\b/,a:()=>({t:'The app is **free** and runs in your browser: analysis, the orientation view, practice, the tilt series, the manual and this offline assistant cost nothing and need no account.\n\nOnly the optional **Claude agent** costs money: it needs your own Claude API key, and every request is billed in tokens to that key\'s Anthropic account.',acts:[manBtn('claude')]})},
 {id:'material',re:/\b(silicon|si|germanium|ge|steel|copper|gold|platinum|titanium|nickel|iron|zinc|tungsten|graphene|sapphire|gan|inp|sic|zno|perovskites?|oxides?|metals?|polymers?|other (materials?|crystals?)|different (materials?|crystals?)|another (material|crystal)|any (material|crystal)|non.?gaas)\b/,a:()=>({t:'Only **GaAs and AlGaAs** (zinc blende, 300 kV). The master pattern, the dictionary and the network were all simulated and trained for this crystal, so patterns of other materials would be matched against the wrong bands. Another material needs new abTEM simulations and a rebuilt master pattern in the notebook.',acts:[manBtn('limits')]})},
];
// Words that belong to this app. A question with none of them is not answered from a loose manual match.
const DOMW=new Set(('tilt tilting alpha beta zone axis axes pole poles band bands kikuchi pattern patterns beam align aligned alignable alignment stage holder crystal orientation euler ipf example examples '+
 'network neural cnn match score lead uncertainty uncertain error accuracy accurate reject rejected haadf shadow detector practice simulator simulated series calibration calibrate setting settings '+
 'rotation camera manual model gaas algaas lattice diffraction bragg reach reachable target nearest flucam tiff png jpeg image report csv theme degree degrees move step backlash twin master dictionary fit '+
 'hrstem stem tem microscope electron trust sure confident limit limits').split(' ').map(stem));

// ---------- manual search: tf-idf over sections ----------
const DOCS=MANUAL.map(s=>{const plain=s.h.replace(/<[^>]+>/g,' ').replace(/&[a-z]+;/g,' '),tk=[...toks(s.t),...toks(s.t),...toks(s.t),...toks(s.k),...toks(s.k),...toks(s.s),...toks(plain)],tf={};for(const w of tk)tf[w]=(tf[w]||0)+1;return{s,tf,len:tk.length}});
const DF={};for(const d of DOCS)for(const w in d.tf)DF[w]=(DF[w]||0)+1;
function rankManual(text){const q=[...new Set(toks(text))];return DOCS.map(d=>{let sc=0;for(const w of q)if(d.tf[w])sc+=(1+Math.log(d.tf[w]))*Math.log(1+DOCS.length/DF[w]);return{sc:sc/Math.sqrt(q.length||1),s:d.s}}).sort((a,b)=>b.sc-a.sc)}
function searchManual(text){return rankManual(text)[0]||null}

// Route a message (commands are handled before this): out-of-scope topics, a clear question, the manual, "did you mean", or an honest "I don't know".
function routeQ(text){const t=normT(text),tk=new Set(toks(text)),dom=[...tk].some(w=>DOMW.has(w));
 const near=NEAR.find(n=>n.re.test(t));if(near)return{k:'near',n:near};
 const sc=QS.map(q=>({q,re:q.re.test(t),kw:q.kw.split(' ').filter(w=>tk.has(stem(w))).length})).sort((a,b)=>(b.re*3+b.kw)-(a.re*3+a.kw));
 if(sc[0].re)return{k:'q',q:sc[0].q};                                  // the question patterns are specific: trust them
 if(!dom)return{k:'none'};
 const R=rankManual(text),m=R[0],few=tk.size<2;                       // one word alone ("tilt", "report") is too vague to answer
 if(m&&m.sc>=1.6&&!few)return{k:'man',s:m.s};
 const opts=sc.filter(x=>x.kw>0).slice(0,2).map(x=>({q:x.q}));for(const r of R.slice(0,3))if(opts.length<3&&r.sc>=.8)opts.push({s:r.s});
 return opts.length?{k:'ask',opts}:{k:'none'}}
// For the self-test: where a message would go, without running any command.
function classify(text){const t=normT(text);if(CMDS.some(([re])=>re.test(t)))return'cmd';const r=routeQ(text);return r.k==='q'?'q:'+r.q.id:r.k==='near'?'near:'+r.n.id:r.k==='man'?'man:'+r.s.id:r.k}
async function answer(text){const t=normT(text);
 for(const[re,fn]of CMDS)if(re.test(t)){const r=await fn(t);if(r!==undefined)return r;}
 const r=routeQ(text);
 if(r.k==='near')return r.n.a(t);
 if(r.k==='q')return r.q.a(t);
 if(r.k==='man')return{t:r.s.s,acts:[manBtn(r.s.id)]};
 if(r.k==='ask')return{t:'I am not sure what you mean. Did you mean one of these?',acts:r.opts.map(o=>o.q?askBtn(o.q.q):manBtn(o.s.id))};
 const k=ready(),acts=[askBtn('help'),['Search the manual',()=>gotoManual(null)]];
 if(k)acts.unshift(['Ask Claude instead',()=>{setMode(true);setTimeout(()=>ask(text),60)}]);
 return{t:'That is outside what I know. I am the offline assistant: scripted, without internet, and I only know this app, the current result and the manual.'+(k?' The Claude agent can take free questions.':' For free questions, switch to the Claude agent (it needs your own Claude API key).')+'\n\nType **help** to see everything I understand.',acts}}
let thinking=false;
async function ask(text){if(AG.on)return agentAsk(text);text=String(text).trim();if(!text||thinking)return;thinking=true;say(text,{me:true});
 const ty=document.createElement('div');ty.className='msg typing';ty.innerHTML='<i></i><i></i><i></i>';$('log').append(ty);$('log').scrollTop=1e9;await wait(matchMedia('(prefers-reduced-motion:reduce)').matches?0:260);
 let r;try{r=await answer(text)}catch(e){r='Something went wrong there: '+e.message}ty.remove();thinking=false;
 if(r===null||r===undefined)return;if(typeof r==='string')say(r);else say(r.t,{acts:r.acts})}

// ---------- suggestion chips ----------
function chips(){let c;const q=cur&&cur.q;
 if(mode==='O')c=q&&q.axes&&q.ok?['Is this alignable?','Fly through','What are the Euler angles?','Target the nearest zone axis']:['Use all zone axes','Load example 1'];
 else if(mode==='M')c=['How accurate is it?','How does it work?','What is a zone axis?','What are the limits?'];
 else if(mode==='S')c=['Add the examples','How does calibration work?','Export the CSV'];
 else if(mode==='P')c=q&&q.ok&&q.mis<TARGET?['New sample','Use a faulty β stage','Show the true position']:['Take the suggested move','Auto-align','Why is β provisional?','New sample'];
 else c=!q?['Show the aligned example','help']:!q.ok?['Why was it rejected?','Show the raw image','Next example']:q.mis<TARGET?['Am I aligned?','Next example','How accurate is it?']:q.axes?['Is this alignable?','Which zone axes can I reach?','Which way do I tilt?','How sure are you?','Show the orientation']:['Which way do I tilt?','How sure are you?','What does the network say?','Why is β provisional?'];
 c=c.concat('What can I ask?');$('chips').innerHTML=c.map(x=>`<button type="button">${esc(x)}</button>`).join('');[...$('chips').children].forEach((b,i)=>b.onclick=()=>ask(c[i]==='What can I ask?'?'help':c[i]))}
$('ask').onsubmit=e=>{e.preventDefault();const v=$('q').value;$('q').value='';ask(v)};
$('cClear').onclick=()=>{if(AG.busy)return;AG.hist.length=0;$('log').innerHTML='';say('Cleared. Ask me anything about the pattern or the app.')};

// ---------- example phrases in the input box ----------
const HINTS=['Ask, or type help…','Try: is this alignable?','Try: target <112>','Try: which way do I tilt?','Try: show the orientation','Try: how sure are you?','Try: load the aligned example','Try: what can I ask?'];
let hintI=0;setInterval(()=>{const q=$('q');if(document.activeElement===q||q.value||AG.on||AG.busy)return;hintI=(hintI+1)%HINTS.length;q.placeholder=HINTS[hintI]},4500);

// ---------- start ----------
(async()=>{say(MODEL==='axes'?'Hello. I read Kikuchi patterns of GaAs and AlGaAs, find the crystal orientation, tell you whether a zone axis can be reached and how to tilt the stage there. I work offline from your result and the manual. Example 1 is loaded; open your own pattern or ask me "is this alignable?". Type **help** to see everything I understand.':'Hello. I read Kikuchi patterns of GaAs and AlGaAs near [110] and tell you how to tilt the stage. I work offline from your result and the manual. Example 1 is loaded; open your own pattern or ask me anything. Type **help** to see everything I understand.');
 const h=location.hash.slice(1);await example(0);if(/^m-/.test(h))gotoManual(h.slice(2));else if({practice:1,series:1,manual:1,orientation:1}[h])tab({practice:'P',series:'S',manual:'M',orientation:'O'}[h])})();
