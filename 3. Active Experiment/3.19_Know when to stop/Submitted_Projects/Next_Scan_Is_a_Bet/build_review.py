"""Compute spatial agreement on the original aligned crops, not the display JPEGs."""
import argparse,json
from pathlib import Path
import numpy as np
from reliable_sem.core import Dataset, normalize, otsu
p=argparse.ArgumentParser()
p.add_argument('processed',type=Path)
args=p.parse_args()
d=Dataset(str(args.processed))
assets=Path('dist/assets')
rounds=json.loads((assets/'game-data.js').read_text().split(' = ',1)[1].strip().rstrip(';'))
for r in rounds:
    y=d.label(r['id']).astype(bool)
    for key,view in [('stop','bse_low'),('switch','se_low'),('slow','bse_high')]:
        a=normalize(d.image(r['id'],view))
        m=a>otsu(a)
        v=r['views'][key]
        assert abs(v['pct']-100*m.mean())<1e-8
        v['iou']=100*(m&y).sum()/(m|y).sum()
(assets/'review-data.js').write_text('export const rounds = '+json.dumps(rounds,separators=(',',':'))+';\n')
for r in rounds:
    print(r['id'],r['kind'],r['etch'],round(r['truth'],1),[(k,round(abs(v['pct']-r['truth']),1),round(v['iou'],1)) for k,v in r['views'].items()])
