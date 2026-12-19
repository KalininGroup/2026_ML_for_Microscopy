"""Optional cross-check: copy the ORIGINAL organizer twinlitho.py beside this file."""
from dataclasses import replace
import numpy as np
import benchmark_model as ours
import twinlitho as official
p=ours.Process(dx=2,dy=-1)
q=official.Process(dx=2,dy=-1)
a=ours.TwinLitho(p); b=official.TwinLitho(q)
for family in ('lines','dots','rings','bowtie'):
    for seed in (0,101,205):
        m=ours.geometry(family,seed); n=official.geometry(family,seed)
        assert np.array_equal(m,n), (family,seed,'geometry')
        assert np.allclose(a.forward(m),b.forward(n)), (family,seed,'forward')
        assert np.allclose(a.inverse(m)[0],b.inverse(n)[0]), (family,seed,'inverse')
print('PASS — reconstructed original benchmark matches official module on 12 geometries.')
