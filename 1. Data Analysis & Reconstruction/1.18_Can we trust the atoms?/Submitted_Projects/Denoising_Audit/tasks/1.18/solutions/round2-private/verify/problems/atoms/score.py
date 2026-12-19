import json,os,math
from pathlib import Path
d=Path(os.environ['ATOM_ROOT'])/os.environ['ATOM_SEED']
m=json.loads(Path('output.json').read_text())
a=json.loads((d/'gauss1.json').read_text())
b=json.loads((d/(m+'.json')).read_text())
assert m==b['method'] and a['images_sha256']==b['images_sha256']
scores={}
for g in range(24):
    name="s%s-g%02d"%(a['seed'],g)
    keys=[name+'-'+str(i) for i in range(8)]
    keys.sort(key=lambda i:(-a['records'][i]['rank'],i))
    for q in (4,6):
        rows=[b['records'][i]['sites'] for i in keys[:q]]
        tp=sum(len(r['matched']) for r in rows)
        den=sum(len(r['xy'])+len(a['records'][k]['truth']) for r,k in zip(rows,keys))
        scores[name+'_'+str(q)]=1-2*tp/den
assert scores==b['instances'] and len(b['records'])==192
result=dict(score=sum(scores.values())/48,instances=scores)
assert math.isclose(result['score'],b['score'],abs_tol=1e-12)
Path(os.environ['HILLCLIMB_RESULT']).write_text(json.dumps(result))

