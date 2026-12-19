"""Loop6/try1: smoke test of run() control flow with a fake microscope (no twin) (development only)."""
import sys, importlib.util, pickle, math
import numpy as np
from types import SimpleNamespace as NS
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk6', LAB + '../../loop6/find_particles/try1/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

for p in [(40, 120, 1.0, 1.6), (20, 60, 1.0, 1.6), (10, 30, 3.0, 50), (40, 120, 3.0, 50), (80, 240, 1.0, 1.6)]:
    print(p, mod._choose_defocus_um(2.93603, 200e3, p[:2], p[2:]))
print('lambda 200kV pm', mod._wavelength_m(200e3) * 1e12, '300kV', mod._wavelength_m(300e3) * 1e12)
print('spiral h=1', mod._spiral_grid(1))
print('spiral h=2 len', len(mod._spiral_grid(2)), mod._spiral_grid(2)[:12])
g = mod._spiral_grid(2)
print('adjacent', all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(g[:-1], g[1:])))

D = pickle.load(open(LAB + 'm6seed249.pkl', 'rb'))
tiles = {ij: np.asarray(img, dtype=np.float64) for ij, img in D['tiles']}
rec = {'pos': (0.0, 0.0), 'defocus': 0.0, 'calls': 0, 'moves': []}
FOV = 1024 * 2.93603e-9


class Cam:
    def acquire_camera_image(self, cam, n, exp):
        rec['calls'] += 1
        # nearest stored tile to the commanded position (x step 2004 nm)
        best = min(tiles, key=lambda ij: math.hypot(ij[0] * 2.004e-6 - rec['pos'][0], ij[1] * 2.004e-6 - rec['pos'][1]))
        x = tiles[best]
        if n != 1024:
            x = np.ones((n, n))
        else:
            x = (1.0 + x) * 1000.0
        return NS(data=x, metadata=NS(binary_result=NS(pixel_size=NS(x=FOV / n))))


class Stage:
    @property
    def position(self):
        return NS(x=rec['pos'][0], y=rec['pos'][1])

    def absolute_move(self, p):
        rec['pos'] = (p.x, p.y); rec['moves'].append((p.x, p.y))


class Mag:
    nominal = 20000
    value = 20000
    available_values = [NS(nominal=10000), NS(nominal=20000), NS(nominal=40000)]


class Tem:
    defocus = 0.0


m = NS(specimen=NS(stage=Stage()), acquisition=Cam(), source=NS(acceleration_voltage=200000.0),
       optics=NS(magnification=NS(value=Mag.available_values[1], available_values=Mag.available_values), intensity=0.457138,
                 focusing=NS(tem=Tem())))
for q in ((40, 120, 1.0, 1.6), (20, 60, 3.0, 50)):
    rec.update(pos=(0.0, 0.0), calls=0, moves=[])
    Tem.defocus = 0.0
    res = mod.run(m, size_nm=q[:2], aspect=q[2:])
    print('query', q, 'defocus_applied', res.get('defocus_applied_um'), 'fringe', res.get('fringe_period_nm'), 'voltage', res.get('acceleration_voltage_v'),
          res.get('voltage_assumed'), 'tiles', res.get('n_tiles'), 'per side', res.get('raster_tiles_per_side'), 'cov', res.get('box_coverage'),
          'ret', res.get('returned_total'), 'err', res.get('error'), 'notes', res.get('notes'), 'calls', rec['calls'], 'defocus end', Tem.defocus)
# fake microscope that does not report the voltage
m2 = NS(specimen=NS(stage=Stage()), acquisition=Cam(), source=NS(),
        optics=NS(magnification=NS(value=Mag.available_values[1], available_values=Mag.available_values), intensity=0.457138,
                  focusing=NS(tem=Tem())))
rec.update(pos=(0.0, 0.0), calls=0, moves=[])
res = mod.run(m2, size_nm=(40, 120), aspect=(1.0, 1.6))
print('no voltage:', res.get('defocus_applied_um'), res.get('voltage_assumed'), res.get('notes'))
