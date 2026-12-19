"""Verify the bundled calibration vectors from archive 0 with no test set."""
from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).parent
sys.path.insert(0,str(here))
import external
external.cv2.setNumThreads(1)
a,_=external.extract(Path(sys.argv[1]),0)
rows=[r for r in a if abs(r['wd'])<5]
stored=json.loads((here/'eligible.json').read_text())
assert len(stored)==len(rows)==55
for r,x in zip(rows,stored):
    assert x['series']==r['series']
    for k in ('target','wd','pair'):np.testing.assert_allclose(r[k],x[k],rtol=1e-6,atol=1e-6)
print('All 55 calibration vectors reproduced from archive 0.')

