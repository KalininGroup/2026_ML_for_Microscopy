// Reads the 56 test images written by bench_axes.py with gui/orient.js and reports the accuracy as the notebook does.
const fs=require('fs'),path=require('path'),dir=process.argv[2],GUI=path.join(__dirname,'..');
global.atob=global.atob||(s=>Buffer.from(s,'base64').toString('latin1'));
eval(fs.readFileSync(path.join(GUI,'axes_data.js'),'utf8').replace('const AXES','global.AXES'));
const ORI=require(path.join(GUI,'orient.js'));ORI.setModel(AXES);
const tests=JSON.parse(fs.readFileSync(path.join(dir,'tests.json'))),med=a=>{const s=[...a].sort((x,y)=>x-y),m=s.length>>1;return s.length?s.length%2?s[m]:(s[m-1]+s[m])/2:NaN};
let t0=Date.now();ORI.dictionary();console.log(`dictionary ready in ${Date.now()-t0} ms`);
const rows=[];
tests.forEach((t,i)=>{const img=new Float32Array(fs.readFileSync(path.join(dir,`t${i}.f32`)).buffer.slice(0)),H=ORI.clean(img,t.size,t.size,t.center);
 const s=Date.now(),r=ORI.read(H,t.size,t.size,t.center),sec=(Date.now()-s)/1e3;
 const off=r.variants.map(v=>{const m=ORI.mm(v,ORI.tr(r.G));return[m[0][2]/ORI.D2R,m[1][2]/ORI.D2R]}),est=Math.hypot(ORI.spread(off.map(o=>o[0])),ORI.spread(off.map(o=>o[1])));
 const cnnErr=Math.min(...ORI.ROTATIONS.map(S=>Math.acos(Math.max(-1,Math.min(1,ORI.dot(ORI.mv(S,r.cnn.beam),t.G[2]))))/ORI.D2R));
 rows.push({...t,accepted:r.accepted,method:r.method,score:r.score,beam:ORI.beamError(r.G,t.G),full:ORI.misorientation(r.G,t.G),est,cnn:cnnErr,sec});
 if(process.stdout.isTTY)process.stdout.write(`\r${i+1} of ${tests.length}`)});
console.log('');
const good=rows.filter(r=>r.accepted&&r.full<2),wrong=rows.filter(r=>r.accepted&&r.full>=2);
console.log('zone   crystal  tests accepted  CNN class err  median beam err  largest');
for(const m of['GaAs','AlGaAs'])for(const z of[...new Set(rows.map(r=>r.zone))]){const all=rows.filter(r=>r.material===m&&r.zone===z),g=good.filter(r=>r.material===m&&r.zone===z);
 console.log(`<${z}>  ${m.padEnd(7)} ${String(all.length).padStart(5)} ${String(g.length).padStart(8)} ${med(g.map(r=>r.cnn)).toFixed(3).padStart(14)} ${med(g.map(r=>r.beam)).toFixed(3).padStart(16)} ${Math.max(...g.map(r=>r.beam)).toFixed(3).padStart(8)}`)}
console.log(`\n${rows.filter(r=>r.accepted).length} of ${rows.length} test patterns accepted, ${wrong.length} of these wrong.`);
console.log(`CNN + fit: median beam error ${med(good.map(r=>r.beam)).toFixed(3)} deg, largest ${Math.max(...good.map(r=>r.beam)).toFixed(3)} deg; CNN alone ${med(rows.map(r=>r.cnn)).toFixed(2)} deg; ${med(rows.map(r=>r.sec)).toFixed(2)} s per pattern`);
console.log(`Error estimated from the image itself: median ${med(good.map(r=>r.est)).toFixed(3)} deg. True error below twice the estimate in ${Math.round(100*good.filter(r=>r.beam<2*r.est).length/good.length)}% of cases.`);
console.log('BENCH_AXES '+JSON.stringify({n:rows.length,accepted:rows.filter(r=>r.accepted).length,wrong:wrong.length,median:med(good.map(r=>r.beam)),worst:Math.max(...good.map(r=>r.beam)),cnn:med(rows.map(r=>r.cnn)),sec:med(rows.map(r=>r.sec)),est:med(good.map(r=>r.est)),
 zones:[...new Set(rows.map(r=>r.zone))].map(z=>[z,...['GaAs','AlGaAs'].map(m=>{const g=good.filter(r=>r.material===m&&r.zone===z);return[rows.filter(r=>r.material===m&&r.zone===z).length,g.length,+med(g.map(r=>r.beam)).toFixed(4),+Math.max(...g.map(r=>r.beam)).toFixed(4)]})])}));
