"""Read-only observation of skill code via CPython events. Never imported by a skill."""
import sys,json,time,hashlib,shutil,tempfile
from pathlib import Path
import numpy as np
from mlm3 import skills as ev
name,spec,first,last,order=sys.argv[1:]
seeds=list(range(int(first),int(last)+1))
assert seeds and min(seeds)>=1 and max(seeds)<=60
H,A,F='eucentric_height','center_c2_aperture','tem_autofocus'
tasks=[dict(zip('fhapr',ev.TASKS))[k] for k in order]
folder=tempfile.TemporaryDirectory(dir='../control-cache')
root=Path(folder.name).resolve()
files={}
for t in tasks:
    p=Path('integrated_skills' if t not in [H,A,F] else 'original')/(t+'.py')
    for part in spec.split(','):
        alt=Path(part)/p.name
        if alt.is_file():p=alt
    shutil.copy(p,root/p.name)
    files[t]=[str(p),hashlib.sha256(p.read_bytes()).hexdigest()]
events=[]
images=[]
mon=sys.monitoring
mon.use_tool_id(4,'control')
def call(code,offset,fn,arg):
    r=events[-1]
    k=getattr(fn,'__name__','')
    if k=='acquire_camera_image':r['acquisitions']+=1
    if k=='absolute_move':
        r['moves']+=1
        f=sys._getframe(1).f_locals
        r['motion'].append({key:f[key] for key in ['a','dz'] if key in f and np.isscalar(f[key])})
def returned(code,offset,value):
    f=sys._getframe(1).f_locals
    k=code.co_name
    r=events[-1]
    if k=='register':
        parent=sys._getframe(2).f_locals
        if 'angles' not in parent:return
        angles=parent['angles']
        px=parent['im'].metadata.binary_result.pixel_size.x*1e9
        peak=f['r']
        item=dict(request_rad=[-parent['t'],parent['t']],actual_rad=angles,span_rad=angles[1]-angles[0],
            sine_span=np.sin(angles[1])-np.sin(angles[0]),px_nm=px,shape=list(f['a'].shape),
            std=[float(f[n].std()) for n in ('a','b')],peak=float(peak.max()),shift_rc=value[0].tolist(),confidence=value[1])
        r['pairs'].append(item)
        if name.startswith(('diag','iso','study')):images.append((len(events),len(r['pairs']),f['a'],f['b']))
    if k=='choose' and r['task']==H:
        r['pairs'][-1]['proposal_nm']=value
    if k=='measure' and r['task']==A:
        r['measurements'].append(dict(samples=[[float(i),c.tolist()] for i,c in f['samples']],step_um=value.tolist()))
    if k=='run':
        if 'xs' in f and 'ys' in f:r['curve']=[f['xs'],f['ys']]
        r['output']=value
        if 'history' in f:r['history']=f['history']
def start(code,offset):
    if code.co_name not in ['run','register','choose','centroid','measure','pair','read','sample','sweep','acquire'] or not code.co_filename.startswith(str(root)+'/'):
        return mon.DISABLE
    task=Path(code.co_filename).stem
    if code.co_name=='run':
        events.append(dict(task=task,seed=seeds[len(events)%len(seeds)],moves=0,acquisitions=0,motion=[],pairs=[],measurements=[]))
    mask=mon.events.CALL
    if code.co_name=='run' or (task==H and code.co_name in ('register','choose')) or (task==A and code.co_name=='measure'):mask|=mon.events.PY_RETURN
    mon.set_local_events(4,code,mask)
def unwind(code,offset,exc):
    if code.co_name!='run' or not code.co_filename.startswith(str(root)+'/'):return
    f=sys._getframe(1).f_locals
    if 'history' in f:events[-1]['history']=f['history']
    events[-1]['raised']=repr(exc)
mon.register_callback(4,mon.events.PY_UNWIND,unwind)
mon.register_callback(4,mon.events.PY_START,start)
mon.register_callback(4,mon.events.CALL,call)
mon.register_callback(4,mon.events.PY_RETURN,returned)
t=time.perf_counter()
mon.set_events(4,mon.events.PY_START|mon.events.PY_UNWIND)
try:result=ev.evaluate(root,seeds,tasks=tasks,port=7536)
finally:mon.set_events(4,0)
elapsed=time.perf_counter()-t
assert len(events)==len(tasks)*len(seeds)
def convert(x):return x.tolist() if hasattr(x,'tolist') else str(x)
for row in events:
    if row['task']!=H:continue
    run=result['tasks'][H]['runs'][seeds.index(row['seed'])]
    for q in row['pairs']:
        if 'proposal_nm' in q:
            c=q['proposal_nm']
            q['rejection']='low confidence' if q['confidence']<12 else 'invalid geometry or range' if abs(c)>115000 else None
            q['applied']=bool(230<=abs(c)<=115000)
    row['correction_applied']=any('command_nm' in v for v in row.get('history',[])) if 'history' in row else any(q.get('applied') for q in row['pairs'])
raw=dict(name=name,spec=spec,tasks=tasks,seeds=seeds,sources=files,wall_s=elapsed,official=result,events=events)
Path('experiments/raw/'+name+'.json').write_text(json.dumps(raw,default=convert,indent=2,allow_nan=False))
for i,j,a,b in images:np.savez(f'../control-cache/{name}-{i}-{j}.npz',a=a,b=b)
print('completed',name,elapsed,result['score'])
