"""Private, offline nested-range test on SEM-FASTGym recordings. No instrument interface."""
import sys, pathlib, hashlib, csv, json, time, itertools, argparse, datetime, platform, os
from pathlib import Path
import numpy as np
from collections import defaultdict, Counter
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE/'upstream'),str(HERE/'upstream/scripts')]
if os.environ.get('SEM_OLD_DEPS'):
    deps=Path(os.environ['SEM_OLD_DEPS'])
    sys.path.extend([str(deps/'gym-deps'),str(deps/'onnx-deps')])
from sem_fastgym import SEMSimulator
import control as ctl
import afas_rl_v2 as af
import cv2, onnxruntime, scipy

def require(ok,reason):
    if not ok:raise ValueError(reason)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def js(f):return json.loads(Path(f).read_bytes())
def record(f,d):
    with Path(f).open('x',encoding='utf-8') as fp:json.dump(d,fp,indent=2,allow_nan=False)
def rows(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def now():return datetime.datetime.now().astimezone().isoformat()
def hardware():
    return [platform.python_version(),np.__version__,cv2.__version__,onnxruntime.__version__,scipy.__version__]
selection=js(HERE/'selection.json')
fields=selection['selected']
starts=list(itertools.product(range(-3,4),repeat=3))
metadata={r['volume_id']:r for r in rows(HERE/'volumes.csv')}
policies={'both':None,'remember':'remember','retry':'retry','reverse':'reverse'}
class Nested(SEMSimulator):
    def __init__(self,src,v):
        super().__init__(src,volume_id=v,max_steps=25,seed=0,open_world_margin=None)
        self.grid=self._get_grid_images(v)
        require(tuple(self.grid.half)==(4,4,4),'need native nine-cube')
        self.pics={}
        self.limit=4
    def _render_at(self,offset):
        if offset not in self.pics:self.pics[offset]=super()._render_at(offset)
        return self.pics[offset]
    def begin(self,v,p):
        self.reset(volume_id=v,start=p)
    def step(self,dz=0,dx=0,dy=0):
        before=self._pos_offset
        desired=tuple(a+b for a,b in zip(before,(dz,dx,dy)))
        travel=tuple(max(-self.limit,min(self.limit,x))-a for x,a in zip(desired,before))
        result=super().step(*travel)
        require(max(map(abs,self._pos_offset))<=self.limit,'outside')
        return result

def setup(src,v):
    require(sha(src/'volumes.csv')==sha(HERE/'volumes.csv'),'wrong metadata')
    require(metadata[v]['grid_size']=='9','native shape')
    dac=tuple(int(metadata[v]['step_'+k+'_dac']) for k in ('dz','dsx','dsy'))
    require(dac[1]==dac[2] and all(x>0 for x in dac),'invalid steps')
    ctl.DAC=dac
    af.CONFIG.update(Z_STEP_DAC=float(dac[0]),STIG_STEP_DAC=float(dac[1]),MAX_STEPS_TO_TAKE=24,
       SETTLE_T_MIN=0.,SETTLE_ALPHA=0.,VERBOSE=False)
    require(af.resolve_step_dac(float(metadata[v]['magnification_x'] or 25000))==dac[:2],'native increments')
    return dac

def evaluate(src,dest,v,practice=False):
    if not __debug__:raise SystemExit('Run with assertions enabled')
    if not practice:verify()
    start=time.monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    increments=setup(src,v)
    sim=Nested(src,v)
    require(sim._dac_params(v)[0]==increments,'simulator increments')
    coords=set(itertools.product(range(-4,5),repeat=3))
    require(set(sim.start_offsets(v))==coords,'missing points')
    labels=rows(src/v/'dataset_labels.csv')
    require(len(labels)==729,'labels')
    fingerprints={'dataset_labels.csv':sha(src/v/'dataset_labels.csv')}
    for r in labels:
        q=tuple(int(r['i'+k]) for k in 'zxy')
        coords.remove(q)
        require(sim.grid._files[q].name==r['filename'],'image lookup')
        require(sim.grid.image(q).shape==(388,388) and sim.grid.image(q).dtype==np.uint8,'image format')
        fingerprints[r['filename']]=sha(src/v/r['filename'])
    require(len(fingerprints)==730 and not coords,'incomplete')
    record(dest/'inputs.json',fingerprints)
    actor=ctl.Cached()
    records=[]
    with (dest/'trajectory.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['limit','policy','start','i','top','action','actual','reason','frame','obs'])
        for limit in ([4] if practice else [3,4]):
            sim.limit=limit
            for tag,guard in policies.items():
                for p in starts:
                    sim.begin(v,p)
                    pos=ctl.packed(p)
                    trace=[]
                    def capture(row,reason):
                        actual=ctl.add(p,sim.rel_pos)
                        writer.writerow([limit,tag,pos,row['i'],row['top'],row['action'],ctl.packed(actual),
                                         reason,row['frame'],row['obs']])
                        trace.append((row,actual,reason))
                        return sim.done
                    actions,why=ctl.controller(sim,actor,True,True,capture,guard)
                    end=sim.stop()
                    requests=len(trace)-1
                    target=tuple(end.final_offset)==(0,0,0)
                    stop=why=='agent_stop'
                    require(stop==(actions[-1][0]==actor.stop_action),'stop code')
                    require(why in ('agent_stop','max_steps') and requests<=24 and len(trace)==len(actions),'termination')
                    require(end.steps==len(trace) and trace[-1][1]==tuple(end.final_offset),'step count')
                    require(bool(end.success)==target,'target vs stop')
                    records.append(dict(volume=v,date=metadata[v]['acquired_date'],limit=limit,policy=tag,start=pos,
                      correct=int(target and stop),wrong=int(stop and not target),timeout=int(not stop),
                      hit=int(target),final=ctl.packed(end.final_offset),requests=requests,
                      blocked=sum(int(x['blocked']) for x,_,_ in trace[:-1]),reason=why))
    with (dest/'episodes.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    receipt=dict(volume=v,elapsed_seconds=time.monotonic()-start,completed=now(),versions=hardware(),
          n=len(records),steps=increments,unique_inputs=len(fingerprints)-1,
          hashes={p.name:sha(p) for p in dest.glob('*') if p.is_file()})
    record(dest/'receipt.json',receipt)
    print(v,len(records),'episodes',round(receipt['elapsed_seconds'],2),'seconds',flush=True)
def verify():
    lock=js(HERE/'lock.json')
    require(lock['fields']==fields and hardware()==lock['software'],'lock')
    for k,h in lock['hashes'].items():require(sha(HERE/k)==h,k)
    return lock
if __name__=='__main__':
    app=argparse.ArgumentParser()
    app.add_argument('source',type=Path);app.add_argument('out',type=Path)
    app.add_argument('volume',choices=fields+['vol_16'])
    opts=app.parse_args()
    evaluate(opts.source,opts.out/opts.volume,opts.volume,opts.volume=='vol_16')
