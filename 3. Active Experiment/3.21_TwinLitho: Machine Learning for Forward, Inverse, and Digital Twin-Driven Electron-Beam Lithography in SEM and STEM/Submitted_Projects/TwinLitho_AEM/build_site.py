import numpy as np,base64,json,csv
from pathlib import Path
from twinlitho import *
plans=np.load('plans.npz')
def encode(x):return base64.b64encode(x.astype('<f8').tobytes()).decode()
data={}
for k in plans:
    f,i=k.split('_')
    t=geometry(f,int(i));d=TwinLitho(Process(dx=2,dy=-1)).inverse(t)[0]
    data[k]=[''.join(map(str,t.astype(int).ravel())),encode(plans[k]),encode(d)]
html=Path('site.tpl').read_text(encoding='utf8').replace('DATA_HERE',json.dumps(data))
Path('index.html').write_text(html,encoding='utf8')
rows=[r for r in csv.DictReader(open('all_scores.csv')) if r['method'] in ['Selected U-Net','Physics 35']]
Path('test.cjs').write_text(html.split('<script>')[1].split('const el=')[0]+'const rows='+json.dumps(rows)+"""
let worst=0
for(let r of rows){
 let [bits,net,phys]=data[r.family+'_'+r.seed]
 let a=simulate(Array.from(bits,Number),unpack(r.method=='Physics 35'?phys:net),r.split=='Process shift'?[1.35,.87,4,0]:[1.1,1,2,-1])
 worst=Math.max(worst,Math.abs(a.iou-r.IoU),Math.abs(a.meanDose-r.mean_dose),Math.abs(a.dice-r.Dice))
}
console.log(rows.length,worst);if(!(worst<1e-10))process.exit(1)
""")

