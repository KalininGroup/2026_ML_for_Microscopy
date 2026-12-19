import json,sys,time,traceback
from pathlib import Path
import numpy as np
from PIL import Image
from microscopy import align,challenges,locate,trace
from microscopy.imaging import view8,sharpness
from microscopy.instrument import connect
from microscopy.instrument.fake import CHALLENGE_LOCKED
from microscopy.instrument.panel import parse_panel
from microscopy.locate.recognise import find_target
O=Path(sys.argv[1]); CID='um-asic-pad'; COL=('gtX','gtY','gsX','gsY','apX','apY','scX','scY','stigX','stigY','focus')
T0=time.monotonic()
def say(*a): print(f'[{time.monotonic()-T0:6.1f}s]',*a,flush=True)
def snap(i,n):
    im,ro=patient(i.acquire); Image.fromarray(im).save(O/f'{n}.png'); say(n,'sharp',round(float(sharpness(im)),4),'mean',int(im.mean()),'pix',ro['pixel'],'stage',ro['stage']); return im,ro
def patient(fn,*a,**k):
    end=time.monotonic()+600
    while True:
        try: return fn(*a,**k)
        except Exception as e:
            if getattr(e,'status',None) not in (429,503) or time.monotonic()>end: raise
            say('server busy, waiting'); time.sleep(10)
def meters(ro): return {'gunT':ro.get('gunTransmission'),**parse_panel(ro)}
inst=None
for k in range(40):
    try: inst=connect(specimen='asic',seed=2); break
    except Exception as e:
        if getattr(e,'status',None)!=503: raise
        w=max(getattr(e,'retry_after',None) or 0,15); say('busy, retry in',w,'s'); time.sleep(w)
if inst is None: sys.exit('server stayed busy')
say('sandbox open')
try:
    with trace.run('runs/live-asic-2-'+time.strftime('%H%M%S')) as tr:
        say('trace',tr.path)
        patient(challenges.apply_challenge_start,inst,CID)
        _,ro=snap(inst,'1_start'); say('START',meters(ro)); say('panel',json.dumps(ro.get('panel'),ensure_ascii=False)[:900])
        c0=patient(inst.controls); say('start knobs',{k:c0[k] for k in COL})
        inst.ledger=type(inst.ledger)(sink=inst.ledger.sink); inst.blocked_actions=set(CHALLENGE_LOCKED)
        b=challenges.briefing(CID); n=len(tr.events); t=time.monotonic()
        try:
            r=patient(align.solve,inst,b); say('ALIGN',r.why)
        except Exception: traceback.print_exc()
        say('align took',round(time.monotonic()-t,1),'s',inst.ledger.snapshot())
        for e in tr.events[n:]:
            if e['module']=='align': print('   ',e['t'],e['action'],e['why'],e['params'] if e['action'] in ('focus_step','probe') else '')
        c1=patient(inst.controls); _,ro=snap(inst,'2_after_align'); say('AFTER ALIGN',meters(ro))
        t=time.monotonic(); w=inst.ledger.writes
        maps=[]; import microscopy.locate as L; orig=L.take_overview
        L.take_overview=lambda i:(maps.append(orig(i)),maps[-1])[1]
        try:
            r=patient(locate.solve,inst,b); say('LOCATE',r.answer,r.why,r.debug)
        except Exception: traceback.print_exc()
        say('locate took',round(time.monotonic()-t,1),'s writes',inst.ledger.writes-w)
        if maps:
            m=maps[0]; Image.fromarray((np.clip(m.image,0,1)*65535).astype('uint16')).save(O/'3_map.png'); say('map',m.image.shape,m.pixel_m)
            T={}
            for cid in challenges.challenges_for('asic'):
                h=find_target(m,challenges.spec(cid)); T[cid]=h and h.to_dict(); say('  target',cid,T[cid])
            (O/'targets.json').write_text(json.dumps(T))
        inst.blocked_actions=set()
        for a in ('autoSource','autoLens','autoStigCentre'): patient(inst.act,a)
        ct=patient(inst.controls); say('COLUMN ours-truth',{k:round(c1[k]-ct[k],4) for k in COL[:8]}); say('truth',{k:round(ct[k],4) for k in COL[:8]})
        say('meters at truth',meters(patient(inst.readouts)))
        if maps and T.get(CID):
            patient(inst.set,mag=0.127/1.5e-4); f=patient(inst.controls)['focus']
            snap(inst,'4_pad_ourfocus')
            for a in ('autoFocus','autoStig','autoFocus','autoCB'): patient(inst.act,a)
            ct=patient(inst.controls); say('focus ours-truth um',(f-ct['focus'])*1e6,'stig ours-truth',[round(c1[k]-ct[k],3) for k in ('stigX','stigY')])
            for cid,h in T.items():
                if h:
                    patient(inst.set,stageX=float(np.clip(h['stage_x'],-6e-4,6e-4)),stageY=float(np.clip(h['stage_y'],-6e-4,6e-4)),mag=0.127/(1.5e-4 if cid==CID else 6e-5)); snap(inst,'5_'+cid)
        say('total',inst.ledger.snapshot())
finally:
    inst.s.close(); say('sandbox closed')
