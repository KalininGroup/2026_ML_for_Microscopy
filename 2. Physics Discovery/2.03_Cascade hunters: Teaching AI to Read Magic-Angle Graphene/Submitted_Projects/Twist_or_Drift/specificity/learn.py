"""Spread four independent repeats of each architecture over the four local devices."""
from pathlib import Path
import argparse,subprocess,sys,concurrent.futures
from materials import FIELDS
def run(a):
    scripts=Path(__file__).resolve().parent
    jobs={i:[] for i in range(len(a.devices))}
    for k,arm in enumerate(('local','context','target')):
        for j,field in enumerate(FIELDS):
            for i,seed in enumerate(range(821117,821121)):
                z=(i+j+2*k)%len(a.devices)
                jobs[z].append('%s:%s:%d'%(field,arm,seed))
    def one(j):
        dev=a.devices[j]
        cmd=[sys.executable,'-u',str(scripts/'network.py'),'--root',str(a.root),'--out',
             str(a.out),'--device',dev,'--jobs',*jobs[j]]
        with (a.out/('device'+dev+'.log')).open('a') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    a.out.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.devices)) as pool:
        list(pool.map(one,range(len(a.devices))))
    assert len(list(a.out.glob('*.json')))==24
    print('24 classifiers saved')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    a.devices=a.devices.split(',')
    run(a)
