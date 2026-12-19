import json,sys,time,traceback
from pathlib import Path
import numpy as np
from PIL import Image
from microscopy import align,challenges,locate,trace
from microscopy.align.focus import edge_score
from microscopy.instrument import connect
from microscopy.instrument.fake import CHALLENGE_LOCKED
from microscopy.instrument.panel import parse_panel
from microscopy.locate.recognise import find_target
import microscopy.locate as L
O=Path(sys.argv[1]); CID='um-asic-pad'; COL=('gtX','gtY','gsX','gsY','apX','apY','scX','scY')
T0=time.monotonic()
def say(*a): print(f'[{time.monotonic()-T0:6.1f}s]',*a,flush=True)
def patient(fn,*a,_for=600,_gap=10,**k):
    end=time.monotonic()+_for
    while True:
        try: return fn(*a,**k)
        except Exception as e:
            if getattr(e,'status',None) not in (429,503) or time.monotonic()>end: raise
            say('server busy, waiting'); time.sleep(max(getattr(e,'retry_after',None) or 0,_gap))
def settle(): return patient(inst.wait,2.0)
def knobs(): settle(); return patient(inst.controls)
def snap(n):
    im,ro=patient(inst.acquire); Image.fromarray(im).save(D/f'{n}.png'); s=edge_score(im); say(n,'edge score %.3g signif %.1f'%s,'stage',ro['stage'],'focus',ro['focus']); return im,ro
inst=patient(connect,specimen='asic',seed=2,_for=2700,_gap=30); say('sandbox open')
try:
    run='runs/live-asic-2-'+time.strftime('%H%M%S'); D=Path(run)/'images'; D.mkdir(parents=True)
    with trace.run(run) as tr:
        say('run',run)
        patient(challenges.apply_challenge_start,inst,CID)
        _,ro=snap('1_start'); say('START',ro['gunTransmission'],parse_panel(ro),'frameTime',ro['frameTime'])
        inst.ledger=type(inst.ledger)(sink=inst.ledger.sink); inst.blocked_actions=set(CHALLENGE_LOCKED); b=challenges.briefing(CID)
        for name,mod in (('align',align),('locate',locate)):
            t=time.monotonic(); w=inst.ledger.writes; n=len(tr.events); maps=[]
            if name=='locate':
                orig=L.take_overview; L.take_overview=lambda i:(maps.append(orig(i)),maps[-1])[1]
            try: r=patient(mod.solve,inst,b); say(name.upper(),r.answer,r.why)
            except Exception: traceback.print_exc()
            say(name,'took',round(time.monotonic()-t,1),'s, writes',inst.ledger.writes-w)
            for e in tr.events[n:]:
                if e['module'] in('align','locate') or e['action']=='error': print('   ',e['t'],e['action'],e['why'],e['params'] if e['action'] in('probe','focus_step','autofocus','error') else '',flush=True)
            if name=='align': c1=knobs()
        snap('2_after_locate'); c2=knobs(); m=maps[-1]
        Image.fromarray((np.clip(m.image,0,1)*65535).astype('uint16')).save(D/'3_map.png')
        inst.blocked_actions=set()
        for a in ('autoSource','autoLens','autoStigCentre'): patient(inst.act,a); settle()
        ct=knobs(); say('COLUMN ours minus auto',{k:round(c1[k]-ct[k],3) for k in COL}); say('auto',{k:round(ct[k],3) for k in COL})
        say('meters at auto',parse_panel(settle()['readouts']))
        snap('4_pad_column_truth')
        patient(inst.act,'autoFocus'); cf=knobs(); say('FOCUS ours-auto um (stig uncorrected)',round((c2['focus']-cf['focus'])*1e6,1))
        patient(inst.act,'autoStig'); settle(); patient(inst.act,'autoFocus'); cs=knobs()
        say('FOCUS ours-auto um (after autoStig)',round((c2['focus']-cs['focus'])*1e6,1),'STIG ours-auto',[round(c2[k]-cs[k],3) for k in('stigX','stigY')],'start focus error um',round((challenges.snapshot()[CID]['start']['controls']['focus']-cs['focus'])*1e6))
        snap('5_um-asic-pad_auto')
        for k in (1,2,3,4):
            cid=f'um-asic-m{k}-width'; h=find_target(m,challenges.spec(cid)); say(cid,h and h.to_dict())
            if h: patient(inst.set,stageX=h.stage_x,stageY=h.stage_y,mag=0.127/6e-5); snap(f'6_m{k}')
        say('total',inst.ledger.snapshot())
finally:
    inst.s.close(); say('sandbox closed')
