from pathlib import Path
import numpy as np,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from statistics_pairs import aggregate,Library,summarize_groups,auc
root=Path(sys.argv[1])
(root/'summaries').mkdir(exist_ok=True)
P=Library().labels()
blocks={}
for stress in ['primary','common','continuous','curved','noise']:
    out=blocks[stress]={}
    for kind in ['zoom','gate33','bias33','both33','anchors','anchors_bias','hybrid','hybrid_anchors','centre']:
        f=root/(('dev' if stress=='primary' else 'dev_'+stress) if kind=='zoom' else 'fields_'+stress+'/'+kind)
        data=aggregate(P,f,2)
        out[kind]={}
        for key in ['free','shared','official','nominal','align','marginal16','deleted_free']:
            if key not in data['raw']:continue
            y=data['y'];g=data['group'];s=data['raw'][key]
            out[kind][key]=dict(macro_auc=float(summarize_groups(y,s,g).mean()),pooled_auc=auc(y,s),raw_fpr=float((s[y==0]>0).mean()))
    print(stress,{k:round(v['free']['macro_auc'],4) for k,v in out.items()})
(root/'summaries/pilot_fields.json').write_text(json.dumps(blocks,indent=2)+'\n')
