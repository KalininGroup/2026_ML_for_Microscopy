"""Experiment 2: run try1 skill live on one seed; check restore of defocus / intensity / mag and the F1."""
import sys, importlib.util, json
sys.path.insert(0, '.')
from factory.twin import twin, bench
spec = importlib.util.spec_from_file_location('sk1', 'results/factory_runs/1218-024614_find_particles_X2/loop1/find_particles/try1/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 494
with twin(slot=13) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', seed)
    b = sk.metrics(m)
    i0 = m.optics.intensity; mg0 = m.optics.magnification.value; d0 = m.optics.focusing.tem.defocus
    res = mod.run(m, **params)
    a = sk.metrics(m)
    print('params', params)
    print('check', sk.check(m, 'find_particles', params, truth, res))
    print('defocus true before/after', b['defocus_nm'], a['defocus_nm'])
    print('intensity', i0, '->', m.optics.intensity, ' mag', mg0, '->', m.optics.magnification.value, ' readback defocus', d0, '->', m.optics.focusing.tem.defocus)
    print({k: v for k, v in res.items() if k not in ('positions_nm', 'size_aspect_returned')})
