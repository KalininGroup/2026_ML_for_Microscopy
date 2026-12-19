"""Small closed-loop UI surrogate. All glyphs come from the original screenshots."""
from io import BytesIO
from functools import lru_cache
import random
from PIL import Image


@lru_cache(maxsize=32)
def load(archive, key):
    with Image.open(BytesIO(archive.read(key+'.png'))) as im:
        return im.convert('RGB')


def cases(seed):
    rng = random.Random(seed)
    for i in range(24):
        # Both signed directions for both controls, and both kinds of reversal.
        yield f'loop-{i:02}', dict(nm=-60+(-1 if i&1 else 1)*5*rng.randint(1,3),
              c2=2070+(-1 if i&2 else 1)*5*rng.randint(1,3),
              flip=('f','i',None)[(i//4)%3], layout=i%3, key=rng.randrange(2**30))
    for fault in ('duplicate-report','duplicate-camera','missing-live','wrong-lab',
                  'clock-frozen','clock-backward','clock-blank','mark-conflict',
                  'clipped','lost-camera','lost-report','bad-focus','bad-intensity',
                  'sticky-focus','sticky-intensity','interrupt','dwell-timeout',
                  'wrong-panel','wrong-units','blank'):
        for i in (0,1):
            yield f'{fault}-{i}',dict(fault=fault,layout=i,key=rng.randrange(2**30))


def positions(case, tick):
    mode = case['layout']
    if not mode:
        return (0,0),(0,0)
    rng = random.Random(case['key']+(tick if mode==2 else 0))
    return ((rng.randint(-10,30),rng.randint(2,450)),
            (rng.randint(-28,0),rng.randint(4,140)))


def state(nm,c2,focus,spread,complete):
    return dict(nm=nm,c2=c2,count=focus+spread,focus=int(focus),
                spread=int(spread),complete=bool(complete))


def trajectory(case):
    fault = case.get('fault')
    goal = state(-60,2070,True,True,True)
    if fault:
        if fault=='blank':
            yield 'stop',None
            return
        yield 'confirm',goal
        if fault=='sticky-focus':
            yield 'f w',state(-70,2070,True,True,True)
        elif fault=='sticky-intensity':
            yield 'i w',state(-60,2055,True,True,True)
        elif fault in ('missing-live','interrupt','dwell-timeout'):
            partial = state(-60,2070,True,fault!='interrupt',False)
            for _ in range(5 if fault=='dwell-timeout' else 1):
                yield 'hold',partial
            if fault=='dwell-timeout':
                yield 'stop',partial
            elif fault=='interrupt':
                yield 'confirm',goal
                yield 'done',goal
        else:
            yield 'stop',goal
        return
    nm,c2 = case['nm'],case['c2']
    _,(dx,dy) = positions(case,0)
    yield f'click {478+dx} {114+dy}',None
    # Injections reverse the first requested detent of one knob.
    flip = case['flip']
    for knob,target in [('f',-60),('i',2070)]:
        while (value := nm if knob=='f' else c2)!=target:
            delta = 5 if value<target else -5
            yield knob+(' w' if delta>0 else ' s'), state(nm,c2,knob=='i',False,False)
            if flip==knob:
                delta = -delta
                flip = None
            if knob=='f':
                nm += delta
            else:
                c2 += delta
        if knob=='f':
            yield 'hold',state(nm,c2,False,False,False)
    yield 'confirm',goal
    yield 'done',goal


def render(archive,case,tick,s):
    frame = Image.new('RGB',(1280,800),'#303030')
    fault = case.get('fault') if tick or case.get('fault')=='blank' else None
    if fault=='blank':
        return frame
    report,camera = positions(case,tick)

    def paste(source,box,offset=(0,0)):
        x,y,r,b = box
        img = load(archive,source).crop(box) if isinstance(source,str) else source
        frame.paste(img,(x+offset[0],y+offset[1],r+offset[0],b+offset[1]))

    if s is None:
        paste('e04/002',(16,16,376,295),report)
        paste('e04/002',(460,64,1280,644),camera)
        return frame
    # F12 and F8 are pasted separately. Use time digits from calibration PNGs.
    source = ['e04/005','e04/016','e04/029'][s['count']]
    paste(source,(16,16,376,295),report)
    second = 30+tick
    if fault in ('clock-frozen','clock-backward'):
        second = 30 if fault=='clock-frozen' else 29
    for j,digit in enumerate(str(second)):
        name,idx = [('restored',1),('zero',0),('bad',0),('opening',0),('held',0),
                    ('probe4',1),('bad',1),('zero',1),('held',1),('restored',0)][int(digit)]
        x = 70+idx*8
        tile = load(archive,'calibration/'+name).crop((x,103,x+8,116))
        paste(tile,(70+8*j,103,78+8*j,116),report)
    paste('e04/029' if s['complete'] else 'e04/016',(460,64,1280,644),camera)
    for field,base,box in [('nm',-85,(496,451,550,463)),('c2',2045,(779,423,839,435))]:
        idx = (s[field]-base)//5
        paste(f'calibration/cal{idx}',box,camera)
    black = {
        'wrong-lab':((55,86,151,102),report), 'clock-blank':((70,103,86,116),report),
        'clipped':((820,423,850,435),camera),'lost-camera':((460,64,1280,644),camera),
        'lost-report':((16,16,376,295),report),'bad-focus':((496,451,550,463),camera),
        'bad-intensity':((779,423,839,435),camera),'wrong-panel':((496,133,790,155),camera),
        'wrong-units':((779,413,852,423),camera)
    }
    if fault in black:
        box,offset = black[fault]
        paste((0,0,0),box,offset)
    if fault=='mark-conflict':
        paste('e04/005',(46,148,55,162),report)
    if fault=='duplicate-report':
        paste('e04/005',(16,16,376,175),(0,580 if report[1]<300 else 0))
    if fault=='duplicate-camera':
        paste('e04/005',(460,64,1280,180),(0,600))
    return frame


def drive(archive,case,policy):
    """Stop at the first unsupported branch, never reward ignored proposals."""
    for tick,(expected,s) in enumerate(trajectory(case)):
        buf = BytesIO()
        render(archive,case,tick,s).save(buf,format='PNG',compress_level=1)
        result = policy.step(buf.getvalue())
        yield result
        if expected != result['action']:
            break
