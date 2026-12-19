import json, numpy as np
from abtem.parametrizations import PengParametrization
def _load(p):  # Windows PowerShell '>' writes UTF-16; accept UTF-8 or UTF-16
    b = open(p, 'rb').read()
    for enc in ('utf-8-sig', 'utf-16'):
        try: return json.loads(b.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError): pass
    raise ValueError('cannot decode ' + p)
P=PengParametrization(); tw=_load('c4_audit/twin_f.json'); s=np.array([0,0.1,0.2,0.3,0.5,0.8,1.2])
print('s     ',s)
for el,v in tw.items():
    ref=P.scattering_factor(el)(s); print(el,'twin/ref',np.round(np.array(v)/ref,2),' ref',np.round(ref,2))
