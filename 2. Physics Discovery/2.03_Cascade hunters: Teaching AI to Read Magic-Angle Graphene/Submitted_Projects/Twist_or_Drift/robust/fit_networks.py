"""One fixed factorial run. Use at most one training process per GPU."""
from pathlib import Path
import argparse, sys, os, json, time, subprocess, concurrent.futures
from predict import ACTUAL, SEEDS
from worlds import TRAIN_N


def one(settings,device,jobs):
    for (fov,arm,seed) in jobs:
        path=settings.out/('fov%d_%s_%d'%(fov,arm,seed))
        if path.with_suffix('.json').exists():
            d=json.loads(path.with_suffix('.json').read_text())
            assert d['seed']==seed and d['fov']==fov and d['arm']==arm
            assert d['n_train']==86*TRAIN_N and len(d['epochs'])==36 and path.with_suffix('.npz').exists()
            continue
        print('start',fov,arm,seed,device,flush=True)
        args=[sys.executable,'-u',str(Path(__file__).with_name('training.py')),
              '--device',device,'--arm',arm,'--seed',str(seed),'--fov',str(fov),
              '--root',str(settings.root),'--out',str(settings.out)]
        with path.with_suffix('.log').open('w') as stream:
            subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=True)
        info=json.loads(path.with_suffix('.json').read_text())
        print('finish',fov,arm,seed,device,'seconds',round(info['elapsed_sec'],2),
              'final training accuracy',round(info['epochs'][-1]['train_acc'],5),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    devices=a.devices.split(',')
    # Rotate assignment so each of four GPUs trains each condition once.
    jobs=[(f,arm) for f in (0,3) for arm in ACTUAL]
    order=[]
    for i,seed in enumerate(SEEDS):
        order+=[(f,arm,seed) for f,arm in jobs[i:]+jobs[:i]]
    assert len(set(order))==16
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures=[pool.submit(one,a,d,order[i::len(devices)]) for i,d in enumerate(devices)]
        for fut in futures:
            fut.result()


if __name__=='__main__':
    main()
