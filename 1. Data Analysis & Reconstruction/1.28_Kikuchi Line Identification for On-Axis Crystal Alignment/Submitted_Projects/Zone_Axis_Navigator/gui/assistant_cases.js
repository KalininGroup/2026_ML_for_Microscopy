// Self-test of the offline assistant: where each message should go. Run by opening the page with #test-assistant
// (python gui/build.py --check does this in headless Chrome). Expected: 'cmd' a command, 'q:<id>' a known question,
// 'near:<id>' an out-of-scope topic answered honestly, 'man' a manual section, 'ask' "did you mean", 'none' "outside
// what I know". Several allowed results are separated by |.
const ASSIST_CASES=[
 // commands
 ['help','cmd'],['What can I ask?','cmd'],['load the aligned example','cmd'],['next example','cmd'],['move beta by -0.5','cmd'],
 ['set camera rotation to 171.7','cmd'],['auto align','cmd'],['save the report','cmd'],['target <112>','cmd'],['target the nearest zone axis','cmd'],
 ['show the orientation','cmd'],['fly through','cmd'],['use all zone axes','cmd'],['dark mode','cmd'],['hide the poles','cmd'],['open the manual','cmd'],
 // questions about the result and the app
 ['Which way do I tilt?','q:tilt'],['how far do I need to tilt?','q:tilt'],['Is this alignable?','q:alignable'],['Which zone axes can I reach?','q:reach'],
 ['what are the euler angles?','q:orient'],['Am I aligned?','q:state'],['How sure are you?','q:sure'],['Why was it rejected?','q:reject'],
 ['What are the coloured lines?','q:bands'],['Why is β provisional?','q:beta'],['does AlGaAs vs GaAs matter?','q:material'],['what is the match score?','q:score'],
 ['What is a zone axis?','q:zoneaxis'],['What is a Kikuchi pattern?','q:kikuchi'],['How accurate is it?','q:accuracy'],['Which files is this built from?','q:files'],
 ['What does the network say?','q:network'],['How does it work?','q:method'],['what is the camera rotation?','q:rotation'],['How does calibration work?','q:series'],
 ['What is the practice microscope?','q:practice'],['what is backlash?','q:backlash'],['which file formats work?','q:formats'],['What are the limits?','q:limits'],
 ['what is the lattice constant of GaAs?','q:lattice'],['explain diffraction to a child','q:diffraction'],['who made this?','q:about'],['are you an AI?','q:whoami'],
 ['what does the HAADF detector shadow do to the pattern?','q:reject|man|ask'],['how do I calibrate the alpha scale?','q:series|man|q:settings'],
 // too vague to answer: offer choices
 ['tilt','ask'],['report','ask'],['score','ask'],['stage','ask'],
 // outside the app, but close to it: an honest short answer
 ['What is the band gap of GaAs?','near:property'],['electron mobility in AlGaAs','near:property'],['How do I align the condenser aperture?','near:microscope'],
 ['how do I correct astigmatism?','near:microscope'],['How much does the Claude agent cost?','near:cost'],['is this app free?','near:cost'],
 ['Can you analyse silicon patterns?','near:material'],['does it work for steel?','near:material'],
 // unrelated: no guessing
 ['What is the weather in Paris?','none'],['write me a poem','none'],['tell me a joke','none'],['asdfgh','none'],['What time is it?','none'],
 ['who won the world cup?','none'],['translate hello into French','none'],['what is 2+2?','none'],['recommend a good restaurant','none'],['how old are you?','none'],
];
function runAssistantSelfTest(){const rows=ASSIST_CASES.map(([m,want])=>{const got=classify(m),ok=want.split('|').some(w=>w===got||(w==='man'&&got.startsWith('man:')));return{m,want,got,ok}});
 const bad=rows.filter(r=>!r.ok),pre=document.createElement('pre');pre.id='assistant-selftest';
 pre.textContent=`ASSISTANT SELF-TEST ${rows.length-bad.length}/${rows.length} passed\n`+bad.map(r=>`FAIL "${r.m}": expected ${r.want}, got ${r.got}`).join('\n');
 document.body.prepend(pre);return{pass:rows.length-bad.length,n:rows.length,bad}}
if(location.hash==='#test-assistant')runAssistantSelfTest();
