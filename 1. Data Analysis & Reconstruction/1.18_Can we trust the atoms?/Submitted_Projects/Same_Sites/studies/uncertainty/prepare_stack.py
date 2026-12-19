"""Only after locking. No image transformations beyond conversion to float64."""
import sys,json,hashlib,h5py,numpy as np
from pathlib import Path
src=Path(sys.argv[1])
raw=src.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='46bcb0e17ee8ddfae9d7563832c6148b6dd32250c3a6164d662602cbc78065ad'
with h5py.File(src,'r') as f:
    z=f['data']
    props=json.loads(z.attrs['properties'])
    assert z.shape==(25,512,512) and props['is_sequence']
    assert all(c['scale']==.015625 and c['units']=='nm' for c in props['dimensional_calibrations'][1:])
    x=np.array(z,dtype=float)
    assert np.isfinite(x).all()
    with Path(sys.argv[2]).open('xb') as out:np.save(out,x,allow_pickle=False)
