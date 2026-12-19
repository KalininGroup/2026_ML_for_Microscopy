import pickle
import numpy as np
from PIL import Image
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
t = np.load(LAB + 'seed22_tiles.npz')['tiles']
print(t.shape, [(round(float(x.mean()), 1), round(float(x.std()), 1), float(x.min()), float(x.max())) for x in t])
info = pickle.load(open(LAB + 'seed22_info.pkl', 'rb'))
print(info['intensity_scan'])
print({k: v for k, v in info['out'].items() if k not in ('positions_nm', '_debug')})


def sv(a, name):
    lo, hi = np.percentile(a, [0.5, 99.5])
    Image.fromarray((np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).save(LAB + name)


sv(t[0], 's22_ref.png')
sv(t[1], 's22_cal1.png')
