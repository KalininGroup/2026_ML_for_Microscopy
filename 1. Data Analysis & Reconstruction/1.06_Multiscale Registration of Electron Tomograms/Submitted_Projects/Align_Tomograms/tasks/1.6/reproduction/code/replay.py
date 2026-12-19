"""Independent native score replay. No fitting or landmark code is imported."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import mrcfile
import numpy as np

def replay(data,checkout,volumes):
    revision='07daee431579a27525445f765c48aade109fe9da'
    for name in ['compare.py','utils.py','__init__.py']:
        rel='src/hackathon_alignment/'+name
        assert (checkout/rel).read_bytes()==subprocess.check_output(['git','-C',checkout,'show',revision+':'+rel])
    sys.path.insert(0,str(checkout/'src'))
    from hackathon_alignment.compare import check_correlations_3d

    m=np.array(data['high_to_medium_zyx_voxel'])
    with mrcfile.mmap(volumes/data['medium'],mode='r') as med, mrcfile.mmap(volumes/data['high'],mode='r') as hi:
        q=np.array(data['high_to_medium_xyz_angstrom'])[np.ix_([2,1,0,3],[2,1,0,3])]
        q[:3,:3]*=float(hi.voxel_size.x)/float(med.voxel_size.x)
        q[:3,3]/=float(med.voxel_size.x)
        corners=np.array(np.meshgrid(*[(0,n-1) for n in hi.data.shape])).reshape(3,-1)
        error=np.max(np.abs((m-q)@np.vstack([corners,np.ones(8)])))
        assert error<1e-9
        ss,diff=check_correlations_3d(med.data,(hi.data.copy(),m))
        np.testing.assert_allclose([ss,diff],[data['ssim'],data['difference']],atol=1e-8,rtol=0)
    return data['scan'], data['label']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkout',type=Path)
    p.add_argument('volumes',type=Path)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--skip',type=int,default=0,help='Resume after this many previously checked entries')
    args=p.parse_args()
    poses=json.loads((Path(__file__).resolve().parents[1]/'placements.json').read_text())
    if not 0 <= args.skip < len(poses) or args.jobs < 1:
        p.error('invalid job count or starting offset')
    check = partial(replay, checkout=args.checkout, volumes=args.volumes)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for scan, label in pool.map(check, poses[args.skip:]):
            print(scan, label, 'passed', flush=True)
