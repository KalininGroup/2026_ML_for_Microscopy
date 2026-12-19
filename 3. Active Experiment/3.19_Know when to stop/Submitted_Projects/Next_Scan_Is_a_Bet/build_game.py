"""Rebuild the public game data from the local public HCCI sample checkout."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from reliable_sem.core import Dataset, normalize, otsu

src=Path(__import__('os').environ.get('HCCI_STARTER', 'michack3-reliable-sem'))
out=Path('dist/assets')
manifest=json.loads((out/'manifest.js').read_text().removeprefix('export const fields = ').strip().rstrip(';'))
D=Dataset(str(src/'data/processed'))
fields=[]
for m in manifest:
    roi=m['id']; y=D.label(roi).astype(bool)
    estimates={}; predicted={}
    for action,view in [('stop','bse_low'),('switch','se_low'),('slow','bse_high')]:
        a=normalize(D.image(roi,view))
        p=a>otsu(a)
        predicted[action]=p
        e=m['views']['10:'+view]
        estimates[action]=dict(pct=100*float(p.mean()), dwell=e['dwell'], file=e['file'], id=e['id'])
    xor=predicted['stop']^predicted['switch']
    rgba=np.zeros((*xor.shape,4), np.uint8)
    rgba[xor]=[249,178,47,145]
    overlay='xor-'+m['id']+'.png'
    Image.fromarray(rgba).save(out/overlay,optimize=True)
    truth=100*float(y.mean())
    assert abs(truth-m['fraction'])<1e-8
    fields.append(dict(id=roi,specimen=m['specimen'],kind=m['kind'],etch=m['etch'],width=m['width'],
                       mask=m['mask'], disagreement=overlay, disagreementPct=100*float(xor.mean()),
                       truth=truth, views=estimates))
assert len(fields)==12 and len({f['specimen'] for f in fields})==3
assert abs(fields[0]['views']['stop']['pct']-89)<1
(out/'game-data.js').write_text('export const rounds = '+json.dumps(fields,separators=(',',':'))+';\n')
