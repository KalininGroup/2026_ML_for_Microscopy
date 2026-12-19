import pickle
import sys
import numpy as np
r = pickle.load(open('results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/%s.pkl' % sys.argv[1], 'rb'))
o = r['out']
print({k: v for k, v in o.items() if k not in ('positions_nm',)})
for i in r['imgs']:
    print(i['n'], i['t'], round(i['px'], 3), round(i['wall'], 2) if 'wall' in i else '', float(np.median(i['img'])))
