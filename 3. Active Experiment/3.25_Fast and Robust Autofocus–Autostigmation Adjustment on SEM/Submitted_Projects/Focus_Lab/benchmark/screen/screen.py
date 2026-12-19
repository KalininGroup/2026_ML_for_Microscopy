"""CPU pilot for recorded SEM-FASTGym V1.0, using the official evaluate_controller scorer."""
from pathlib import Path
import os,sys,time,json,csv,hashlib,itertools,subprocess,concurrent.futures,datetime,platform
from collections import Counter
import numpy as np
home=Path(__file__).parent.resolve()
up=home/'evidence/upstream'
sys.path[:0]=[str(up),str(up/'scripts')]
if os.environ.get('SEM_OLD_DEPS'):
    deps=Path(os.environ['SEM_OLD_DEPS'])
    sys.path.extend([str(deps/'gym-deps'),str(deps/'onnx-deps')])
from sem_fastgym import evaluate_controller
import afas_rl_v2 as af
import cv2,onnxruntime
cv2.setNumThreads(1)
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,doc):
    with p.open('x',encoding='utf-8') as f:json.dump(doc,f,indent=2,ensure_ascii=False)
def table(p):return list(csv.DictReader(p.read_text(encoding='utf8').splitlines()))
def calc_gradient(im):
    x=cv2.Sobel(im,cv2.CV_32F,1,0,ksize=3)
    y=cv2.Sobel(im,cv2.CV_32F,0,1,ksize=3)
    return float(np.mean(x*x+y*y,dtype=np.float64))
def mv(j,v):return tuple(v if i==j else 0 for i in range(3))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def plus(a,b):return tuple(x+y for x,y in zip(a,b))
class Strategies:
    """Only images, relative movement and remaining acquisition budget influence the policies."""
    def __init__(self):
        self.actor=af.RLPolicy(str(up/'pretrained/plain47_64_64_32'))
        self.moves={k:mv('ZXY'.index(ax),step) for k,(ax,step) in self.actor.moves.items()}
        self.index={m:k for k,m in self.moves.items()}
        self.cache={}
        self.gcache={}
    def feature(self,img):
        key=hashlib.sha256(img).digest()
        if key not in self.cache:
            self.cache[key]=self.actor.features(af.prepare_roi(img,self.actor.image_hw))
        return self.cache[key]
    def gradient(self,img):
        key=hashlib.sha256(img).digest()
        if key not in self.gcache:self.gcache[key]=calc_gradient(img)
        return self.gcache[key]
    def policy(self,sim,mode):
        builder=af.ObservationBuilder(self.actor.meta)
        prev=delta=forced=None
        trace=[]
        while not sim.done:
            observation=builder.build(self.feature(sim.image),last_action=prev,step_delta=delta)
            pred=self.actor.act(observation)
            act=pred if forced is None else forced
            repeat=forced is not None and act==prev and mode=='retry'
            did_force=int(forced is not None)
            forced=None
            if act==self.actor.stop_action:
                sim.stop()
                break
            before=sim.rel_pos
            _,done,_=sim.step(*self.moves[act])
            if done and sim.outcome=='truncated':break
            delta=sub(sim.rel_pos,before)
            trace.append((pred,act,delta,did_force))
            if not any(delta) and not done and mode in ('reverse','retry'):
                if mode=='retry' and not repeat:forced=act
                else:
                    back=tuple(-int(np.sign(v)) for v in self.moves[act])
                    forced=self.index[back]
            prev=act
        return trace
    def classical(self,sim):
        # Symmetric one-unit coordinate search with charged probes and returns.
        # Alternate each probe with an actual unit return, never jump across the centre for free.
        trace=[]
        def move(d):
            pos=sim.rel_pos
            _,done,_=sim.step(*d)
            if not (done and sim.outcome=='truncated'):
                trace.append((self.index[d],self.index[d],sub(sim.rel_pos,pos),0))
            return done
        while not sim.done:
            improved=False
            for j in (0,1,2):
                if sim.steps_remaining<5:
                    sim.stop();return trace
                center=sim.rel_pos
                best=self.gradient(sim.image);step=None
                for d in (mv(j,-1),mv(j,1)):
                    if move(d):return trace
                    z=self.gradient(sim.image)
                    actual=sub(sim.rel_pos,center)
                    if any(actual) and z>best:
                        best=z;step=actual
                    if any(actual) and move(sub(center,sim.rel_pos)):return trace
                    assert sim.rel_pos==center
                if step:
                    improved=True
                    if move(step):return trace
            if not improved:sim.stop()
        return trace
def process(vol,ds,out,n,conditions,methods,cap,seed):
    dest=out/vol
    dest.mkdir()
    t0=time.time();runner=Strategies()
    save(dest/'begin.json',dict(utc=now(),volume=vol,starts=n,conditions=conditions,methods=methods,cap=cap,seed=seed,
         numpy=np.__version__,onnxruntime=onnxruntime.__version__,opencv=cv2.__version__,python=platform.python_version(),source=sha(__file__)))
    for cond in conditions:
        for mode in methods:
            start=time.time()
            rows=[]
            def run(sim):
                if mode=='floor':
                    sim.stop();trace=[]
                elif mode=='gradient':trace=runner.classical(sim)
                else:trace=runner.policy(sim,mode)
                assert sim.done and len(trace)==sim.result.steps-1
                rows.append(dict(blocks=sum(not any(z[2]) for z in trace),forced=sum(z[-1] for z in trace),path=trace))
            fn=dest/f'{cond}-{mode}'
            scores=evaluate_controller(run,ds,volumes=[vol],max_steps=cap,open_world_margin={'open':2,'clamp':None,'exit':0}[cond],seed=seed,max_starts_per_volume=n or None,save_csv=fn.with_suffix('.csv'))
            eps=scores.pop('episodes')
            assert len(eps)==len(rows)
            scores.update(blocks=sum(r['blocks'] for r in rows),forced=sum(r['forced'] for r in rows),elapsed=time.time()-start)
            with fn.with_suffix('.jsonl').open('x') as h:
                for r,z in zip(rows,eps):
                    h.write(json.dumps({**z,**r},separators=(',',':'))+'\n')
            save(fn.with_suffix('.json'),scores)
            print(vol,cond,mode,scores['n_episodes'],round(scores['exact_success'],4),scores['blocks'],round(scores['elapsed'],1),flush=True)
    save(dest/'complete.json',dict(finished=now(),seconds=time.time()-t0))
def run_job(arg):
    cmd=[sys.executable,'-I','-B','-X','utf8',__file__,'field',*arg]
    subprocess.run(cmd,check=True)
if __name__=='__main__':
    phase,config,folder=sys.argv[1:4]; out=Path(folder).resolve()
    cfg=json.loads(Path(config).read_text(encoding='utf8'))
    ds=Path(os.environ.get('SEM_DATA',str(home.parent/'sem_fastgym_v1'))).resolve()
    if phase=='all':
        assert not out.exists()
        out.mkdir()
        save(out/'started.json',dict(time=now(),sha256=sha(__file__),configuration=cfg,sha_config=sha(config)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
            list(pool.map(run_job,[(str(Path(config).resolve()),str(out),v) for v in cfg['volumes']]))
        save(out/'completed.json',dict(time=now()))
    elif phase=='field':
        process(sys.argv[4],ds,out,cfg['starts'],cfg['conditions'],cfg['methods'],cfg['cap'],cfg['seed'])
    else:raise ValueError(phase)
