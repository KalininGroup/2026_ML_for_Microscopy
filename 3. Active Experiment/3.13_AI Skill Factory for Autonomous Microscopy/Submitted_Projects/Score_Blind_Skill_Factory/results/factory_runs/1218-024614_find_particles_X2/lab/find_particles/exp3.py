"""Live run of try2 on given seeds with the grader's check."""
import sys, importlib.util, time
sys.path.insert(0, '.')
from factory.twin import twin, bench
spec = importlib.util.spec_from_file_location('sk2', 'results/factory_runs/1218-024614_find_particles_X2/loop1/find_particles/try2/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]] or [273, 189]
with twin(slot=13) as port:
    for seed in seeds:
        m = sk.connect(port)
        params, truth = sk.prepare(m, 'find_particles', seed)
        t0 = time.time()
        res = mod.run(m, **params)
        ok, det = sk.check(m, 'find_particles', params, truth, res)
        print(seed, params, 'ok', ok, det, 'time %.1f' % (time.time() - t0), 'images', res.get('n_images'),
              'extra', res.get('n_extra_tiles'), 'tiles_reg', res.get('n_tiles_registered'), 'err', res.get('error'), 'holes', res.get('hole_area_um2_after_each_tile'), 'links', res.get('links'))
        sys.stdout.flush()
