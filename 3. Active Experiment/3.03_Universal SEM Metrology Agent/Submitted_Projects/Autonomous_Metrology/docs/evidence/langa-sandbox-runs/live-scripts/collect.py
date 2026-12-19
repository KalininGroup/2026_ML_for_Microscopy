"""usage: collect.py SPECIMEN SEED START_CHALLENGE. Unscored sandbox only."""
import json,math,sys,time,traceback
from pathlib import Path
import httpx, numpy as np
from PIL import Image
from microscopy import align,challenges,locate,measure,trace
from microscopy.align.focus import edge_score
from microscopy.instrument import connect
from microscopy.instrument.fake import CHALLENGE_LOCKED
from microscopy.instrument.panel import parse_panel
from microscopy.locate.recognise import find_target
import microscopy.locate as L
SP,SEED,CID=sys.argv[1],int(sys.argv[2]),sys.argv[3]
COL=('gtX','gtY','gsX','gsY','apX','apY','scX','scY'); T0=time.monotonic()
def say(*a): print(f'[{time.monotonic()-T0:6.1f}s]',*a,flush=True)
def patient(fn,*a,_for=600,_gap=10,**k):
    end=time.monotonic()+_for
    while True:
        try: return fn(*a,**k)
        except Exception as e:
            if not(getattr(e,'status',None) in (429,503) or isinstance(e,httpx.TimeoutException)) or time.monotonic()>end: raise
            say('waiting:',type(e).__name__,getattr(e,'status','')); time.sleep(max(getattr(e,'retry_after',None) or 0,_gap))
inst=patient(connect,specimen=SP,seed=SEED,_for=2700,_gap=30); inst.s.client.http.timeout=httpx.Timeout(60); say('sandbox open')
run=Path(f'runs/live-{SP}-{SEED}-'+time.strftime('%H%M%S')); D=run/'images'; D.mkdir(parents=True); idx=(D/'index.jsonl').open('a')
def settle(s=2.0): return patient(inst.wait,s)
def knobs(): settle(); return patient(inst.controls)
def snap(n,quiet=False,**kw):
    if kw: patient(inst.set,**kw)
    im,ro=patient(inst.acquire); Image.fromarray(im).save(D/f'{n}.png'); s=edge_score(im); c=patient(inst.controls)
    idx.write(json.dumps({'file':n+'.png','controls':c,'readouts':ro,'score':s})+'\n'); idx.flush()
    say(n,'score %.3g sig %.1f'%s,'' if quiet else (ro['stage'],ro['focus'])); return im,ro
def step(name,fn):
    try: return fn()
    except Exception: say('STEP FAILED',name); traceback.print_exc(limit=3)
try:
    with trace.run(run) as tr:
        say('run',run); patient(challenges.apply_challenge_start,inst,CID)
        _,ro=snap('1_start'); say('START gun',ro['gunTransmission'],parse_panel(ro))
        inst.ledger=type(inst.ledger)(sink=inst.ledger.sink); inst.blocked_actions=set(CHALLENGE_LOCKED); b=challenges.briefing(CID); maps=[]
        orig=L.take_overview; L.take_overview=lambda i:(maps.append(orig(i)),maps[-1])[1]
        for name,mod in (('align',align),('locate',locate)):
            t=time.monotonic(); w=inst.ledger.writes; n=len(tr.events)
            r=step(name,lambda: patient(mod.solve,inst,b))
            say(name.upper(),r and (r.answer,r.why),'took',round(time.monotonic()-t,1),'writes',inst.ledger.writes-w)
            for e in tr.events[n:]:
                if e['action'] in('gun_round','meter_round','meter_frozen','outage','overview','autofocus','error','focus_step'): print('   ',e['t'],e['action'],e['why'],{k:v for k,v in e['params'].items() if k in('focus','score','significance','call')},flush=True)
            if name=='align': c1=knobs()
        snap('2_after_locate'); c2=knobs()
        if maps:
            m=maps[-1]; Image.fromarray((np.clip(m.image,0,1)*65535).astype('uint16')).save(D/'3_map.png'); say('map',m.image.shape,m.pixel_m)
        inst.blocked_actions=set()
        for a in ('autoSource','autoLens','autoStigCentre'): patient(inst.act,a); settle()
        ct=knobs(); say('COLUMN ours-auto',{k:round(c1[k]-ct[k],3) for k in COL})
        for a in ('autoFocus','autoStig','autoFocus'): patient(inst.act,a); settle()
        cs=knobs(); f,sx,sy=cs['focus'],cs['stigX'],cs['stigY']
        say('FOCUS ours-auto um',round((c2['focus']-f)*1e6,1),'STIG ours-auto',round(c2['stigX']-sx,3),round(c2['stigY']-sy,3))
        def close():
            for cid in challenges.challenges_for(SP):
                h=find_target(m,challenges.spec(cid)); say(cid,h and h.to_dict())
                if h: snap('5_'+cid,True,stageX=h.stage_x,stageY=h.stage_y,mag=0.127/max(measure.FOV_M[cid],8e-6))
        step('closeups',close)
        h=find_target(m,challenges.spec(CID)) if maps else None
        if h:
            patient(inst.set,stageX=h.stage_x,stageY=h.stage_y,mag=0.127/6e-5)
            def series():
                for lab,s in (('true',(sx,sy)),('start',(c2['stigX'],c2['stigY']))):
                    for rname,rot in (('r0',0.0),('r90',math.pi/2)):
                        for d in (-120,-60,-25,0,25,60,120): snap(f'7_stig-{lab}_{rname}_df{d:+04d}',True,stigX=sx if lab=='true' else s[0],stigY=sy if lab=='true' else s[1],srot=rot,focus=f+d*1e-6)
            step('series',series)
            def grid():
                for dx,dy in ((.3,0),(-.3,0),(0,.3),(0,-.3)): snap(f'8_dsx{dx:+.1f}_dsy{dy:+.1f}',True,srot=0.0,focus=f,stigX=sx+dx,stigY=sy+dy)
            step('grid',grid)
        say('total',inst.ledger.snapshot())
finally:
    try: inst.s.close(); say('sandbox closed')
    except Exception as e: say('close failed',e)
