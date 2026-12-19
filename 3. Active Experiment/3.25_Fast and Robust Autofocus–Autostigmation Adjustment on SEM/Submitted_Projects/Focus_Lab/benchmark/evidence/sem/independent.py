"""Cross-check from PNGs using relative integer feedback. No simulator or control wrapper."""
import numpy as np
from pathlib import Path
import csv,os,sys,hashlib,time,json,itertools
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'upstream/scripts'))
if os.environ.get('SEM_OLD_DEPS'):
    deps=Path(os.environ['SEM_OLD_DEPS'])
    sys.path.extend([str(deps/'gym-deps'),str(deps/'onnx-deps')])
import cv2,afas_rl_v2 as af
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(f):return json.loads(f.read_bytes())
def rows(f):
    with f.open(newline='',encoding='utf-8-sig') as file:yield from csv.DictReader(file)
def coord(s):return tuple(int(x) for x in s.split())
def replay(pol,tag):
    b=af.ObservationBuilder(pol.meta)
    move=last=None
    loc=[0]*3
    walls={}
    override=None
    first_block=None
    features=yield
    for step in range(25):
        obs=b.build(features,last_action=last,step_delta=move)
        obs_hash=hashlib.sha256(obs.tobytes()).hexdigest()[:16]
        logits=pol.session.run(None,{pol.input_name:obs.reshape(1,-1).astype(np.float32)})[0][0]
        top=int(np.argmax(logits))
        chosen=top
        if step<24:
            if tag=='remember':
                legal=[0]
                for code,(axis,val) in pol.moves.items():
                    j='ZXY'.index(axis)
                    direction=1 if val>0 else -1
                    if direction*(loc[j]+val)<=walls.get((j,direction),9999):legal.append(code)
                chosen=max(legal,key=lambda code:(logits[code],-code))
            elif override is not None:chosen=override
        if chosen==0 or step==24:
            yield top,chosen,None,obs_hash
            return
        axis,val=pol.moves[chosen];idx='ZXY'.index(axis)
        direction=1 if val>0 else -1
        request=[0]*3;request[idx]=int(val)
        features,move=yield top,chosen,request,obs_hash
        last=chosen
        loc[idx]+=move[idx]
        if move[idx]!=val:walls[(idx,direction)]=direction*loc[idx]
        override=None
        if move[idx]!=0:first_block=None
        elif tag=='retry' and first_block is None:
            override=chosen;first_block=chosen
        elif tag in ('retry','reverse'):
            override=next(k for k,(ax,x) in pol.moves.items() if ax==axis and x==-direction)
            first_block=None
def verify_one(pol,src,runs,v):
    folder=runs/v;images=src/v
    receipt=get(folder/'receipt.json')
    for f,h in receipt['hashes'].items():assert sha(folder/f)==h
    paths=get(folder/'inputs.json')
    assert all(sha(images/k)==h for k,h in paths.items())
    cache={}
    for s in rows(images/'dataset_labels.csv'):
        p=tuple(int(s['i'+k]) for k in 'zxy')
        img=cv2.imdecode(np.fromfile(images/s['filename'],dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        feat_image=af.prepare_roi(img,pol.image_hw)
        cache[p]=(pol.features(feat_image),hashlib.sha256(feat_image.tobytes()).hexdigest()[:16])
    assert len(cache)==729
    ends={(int(t['limit']),t['policy'],t['start']):t for t in rows(folder/'episodes.csv')}
    assert len(ends)==2744
    actions=commands=0
    key=lambda t:(int(t['limit']),t['policy'],t['start'])
    for (lim,method,p0),group in itertools.groupby(rows(folder/'trajectory.csv'),key=key):
        summary=ends.pop((lim,method,p0))
        runner=replay(pol,method);next(runner)
        pos=coord(p0)
        feedback=cache[pos][0];n=0;miss=0;done=False
        for row in group:
            assert not done and n==int(row['i'])
            top,act,req,obs=runner.send(feedback)
            assert (top,act,obs,cache[pos][1])==(int(row['top']),int(row['action']),row['obs'],row['frame']),(v,p0,lim,n,method)
            actions+=1
            if req is None:
                assert row['reason']==summary['reason']==('agent_stop' if act==0 else 'max_steps')
                done=True
            else:
                nxt=tuple(max(-lim,min(lim,x+d)) for x,d in zip(pos,req))
                miss+=int(pos==nxt)
                feedback=(cache[nxt][0],tuple(a-b for a,b in zip(nxt,pos)))
                pos=nxt
                n+=1;commands+=1
            assert pos==coord(row['actual'])
        assert done and n==int(summary['requests']) and miss==int(summary['blocked'])
        assert pos==coord(summary['final'])
        assert int(summary['correct'])==int(act==0 and pos==(0,0,0))
    assert not ends
    return dict(volume=v,episodes=2744,commands=commands,actions=actions,images=len(cache))
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    data,runs,out=map(Path,sys.argv[1:4])
    fields=get(here/'selection.json')['selected']
    pol=af.RLPolicy()
    result=[]
    for field in fields:
        for i in range(600):
            if (runs/field/'receipt.json').is_file():break
            time.sleep(2)
        else:raise TimeoutError(field)
        z=verify_one(pol,data,runs,field)
        print(z,flush=True)
        result.append(z)
    with out.open('x') as f:json.dump(result,f,indent=2)
