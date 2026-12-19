"""Build the allowlisted first-field array, preserving original wave axes."""
import hashlib, re, sys, json
from pathlib import Path
import numpy as np
from igor2 import binarywave

def load(manifest):
    rows = [line.split() for line in Path(manifest).read_text().splitlines()]
    assert len(rows)==len(set(h for h,_ in rows))==82
    data=[]
    for n,(h,path) in enumerate(rows,24):
        f=Path(path)
        assert f.name==f'{n}.ibw' and f.parent.name=='dl_merced'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
        w=binarywave.load(path)['wave']
        assert w['labels'][2][1:]==[c+d for c in (b'Height',b'Deflection',b'ZSensor',b'Current') for d in (b'Trace',b'Retrace')]
        assert np.allclose(w['wave_header']['sfA'][:2],86e-9/255,rtol=1e-5,atol=0)
        v=float(re.search(rb'(?:^|[\r\n])SurfaceVoltage:\s*([^\r\n]+)',w['note'])[1])
        assert abs(v-(20-(n-24)//2)/10)<.001
        a=w['wData']
        assert a.shape==(256,256,8) and np.isfinite(a).all()
        data.append(a.transpose(2,0,1)*1e9)
    return np.ascontiguousarray(data)
if __name__=='__main__':
    data=load(sys.argv[1])
    np.save('field.npy',data)
    np.save('trace.npy',np.ascontiguousarray(data[:,6]))
    print(data.shape,data.dtype,hashlib.sha256(Path('trace.npy').read_bytes()).hexdigest())

