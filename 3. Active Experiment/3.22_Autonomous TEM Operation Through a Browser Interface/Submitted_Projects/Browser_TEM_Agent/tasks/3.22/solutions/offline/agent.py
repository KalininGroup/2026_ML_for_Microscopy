"""03-au-hrtem. One PNG observation in, one proposed visible-control action out."""
from io import BytesIO
import json
from pathlib import Path
import sys
from PIL import Image

BOX = {
    'session':(23,56,165,73), 'camera':(760,72,980,92),
    'instrument':(496,133,790,155), 'defocus':(496,440,548,451),
    'intensity':(779,413,852,423), 'time':(23,103,67,116),
    'base':(552,600,696,635), 'exposed':(976,445,1068,475),
    'right':(471,110,481,118), 'down':(471,110,481,118),
    'lab':(22,86,151,102),'labels':(69,132,355,162),'header':(22,118,76,131),
    'count':(77,118,86,131),'of2':(87,118,119,131),
    'focus':(46,133,55,147),'spread':(46,148,55,162),
    'nm':(496,451,550,463),'c2':(779,423,839,435),'live':(496,167,641,199)
}
BANK = json.loads(Path(__file__).with_name('bank.json').read_text())
REF = {k:bytes.fromhex(v) for k,v in BANK.items() if isinstance(v,str)}
GLYPHS = {k:{bytes.fromhex(s):int(n) for n,s in pairs}
          for k,pairs in BANK.items() if isinstance(pairs,list) and k!='seconds_units'}
DIGITS = {bytes.fromhex(k):v for k,v in BANK['digits'].items()}
ZERO = (0,0)


def crop(im, box, shift=ZERO):
    x,y,r,b = box
    dx,dy = shift
    if not (0 <= x+dx < r+dx <= im.width and 0 <= y+dy < b+dy <= im.height):
        raise ValueError('clipped field')
    return im.crop((x+dx,y+dy,r+dx,b+dy)).tobytes()


def locate(im, pixels, key):
    """Match one distinctive scan line, then verify every pixel of the title."""
    x,y,r,b = BOX['camera' if key=='inactive' else key]
    w = r-x
    j = (b-y)//2
    pattern = REF[key]
    stripe = pattern[w*j:w*(j+1)]
    found = None
    pos = pixels.find(stripe)
    while pos >= 0:
        row,col = divmod(pos,im.width)
        offset = col-x,row-j-y
        if col+w<=im.width and j<=row<=im.height-(b-y)+j:
            if crop(im, (x,y,r,b), offset) == pattern:
                if found is not None:
                    raise ValueError('duplicate '+key)
                found = offset
        pos = pixels.find(stripe,pos+1)
    return found


UNITS = {bytes.fromhex(tile) for tile in BANK['seconds_units']}


def clock(im, shift):
    if crop(im, BOX['time'], shift) != REF['time']:
        raise ValueError('unreadable time label')
    n = 0
    for i in range(9):
        x = 70+8*i
        patch = crop(im,(x,103,x+8,116),shift)
        if patch not in DIGITS:
            if i and len(set(patch)) == 1:
                unit = crop(im,(x+8,103,x+16,116),shift)
                if unit not in UNITS:
                    raise ValueError('unknown clock unit')
                return n
            raise ValueError('unreadable seconds')
        n = n*10+DIGITS[patch]
    raise ValueError("clock too long")


def classify(im, key, shift, fixed):
    patch = crop(im, BOX[key], shift)
    choices = GLYPHS[key]
    if patch in choices:
        return choices[patch]
    if fixed and key != 'live':
        # The archived fixed reader accepted small deviations from calibration.
        scores = sorted((sum(abs(a-b) for a,b in zip(patch,ref))/len(patch),n)
                        for ref,n in choices.items())
        d,n = scores[0]
        if d<=2 and all(e-d>=1 or m==n for e,m in scores[1:]):
            return n
    if key=='live':
        return 0
    raise ValueError('unknown '+key)


def arrow(tile):
    return bytes(x>110 for x in tile)


def decode(im, fixed=False):
    if fixed:
        if im.size != (1280,800):
            raise ValueError('unsupported viewport')
        report = camera = ZERO
    else:
        pixels = im.tobytes()
        report = locate(im,pixels,'session')
        # Window focus changes the backing and the antialiasing of the title.
        active = locate(im,pixels,'camera')
        inactive = locate(im,pixels,'inactive')
        if active is not None and inactive is not None:
            raise ValueError('conflicting cameras')
        camera = active or inactive
        if report is None:
            if camera is None and crop(im,BOX['base']) == REF['base']:
                return 'report', {}
            raise ValueError('missing report')
    try:
        for k in ('lab','header','labels','of2'):
            classify(im,k,report,fixed)
        s = {k:classify(im,k,report,fixed) for k in ('count','focus','spread')}
        if s['count']!=s['focus']+s['spread']:
            raise ValueError('inconsistent marks')
    except ValueError:
        if fixed:
            return 'report',{}
        raise
    if camera is None:
        if max(abs(x-y) for x,y in zip(crop(im, BOX['exposed']),REF['exposed']))<=2:
            return 'panel', {}
        raise ValueError('missing camera')
    mark = arrow(crop(im,BOX['right'],camera))
    if mark == arrow(REF['right']):
        return f'click {478+camera[0]} {114+camera[1]}', {}
    if mark != arrow(REF['down']):
        if fixed:
            return 'panel', {}
        raise ValueError('unknown disclosure')
    if not fixed:
        for key in ('instrument','intensity','defocus'):
            if crop(im, BOX[key], camera)!=REF[key]:
                raise ValueError('missing '+key)
        s['seconds'] = clock(im,report)
        s['_heading'] = crop(im,(24,23,324,47),report)
    for k in ('nm','c2'):
        s[k] = classify(im,k,camera,fixed)
    s['complete'] = bool(classify(im,'live',camera,fixed))
    return None,s


def controls(action):
    if action in ('f s','f w','i s','i w'):
        return ['F12','Escape',*action.split(),'F12']
    if action in ('confirm','hold'):
        return ['F12','F12']
    if action.startswith('click '):
        return [action]
    return {'panel':['F8'],'report':['F12']}.get(action,[])


class Agent:
    def __init__(self, mode='guard'):
        if mode not in ('fixed','located','guard'):
            raise ValueError('unsupported policy')
        self.mode = mode
        self.remaining = 52
        self.pending = self.previous = None
        self.holds = 0
        self.setup = set()
        self.closed = False
        self.heading = None

    def step(self, png):
        """Pass bytes, never filenames, trace metadata or simulator state."""
        try:
            if self.closed or self.remaining<=0:
                raise ValueError('episode closed')
            self.remaining -= 1
            with Image.open(BytesIO(png),formats=['PNG']) as im:
                if im.width*im.height>4_000_000 or im.mode not in ('RGB','RGBA'):
                    raise ValueError('unsupported image')
                if im.mode=='RGBA' and im.getchannel('A').getextrema()!=(255,255):
                    raise ValueError('transparent screenshot')
                action,s = decode(im.getchannel('G'), self.mode=='fixed')
            if action:
                if self.mode!='fixed' and (self.previous is not None or action in self.setup):
                    raise ValueError('lost panel or repeated setup')
                self.setup.add(action)
                return dict(action=action, controls=controls(action))
            return self.choose(s)
        except (ValueError,OSError,Image.DecompressionBombError) as err:
            self.closed = True
            return dict(action='stop', controls=[], reason=str(err))

    def choose(self,s):
        heading = s.pop('_heading', None)
        if self.mode == 'guard' and self.pending is not None and heading != self.heading:
            raise ValueError('report heading changed during confirmation')
        self.heading = heading
        now = s.get('seconds')
        event = None
        if self.previous:
            old,requested = self.previous
            if self.mode=='guard' and now<old['seconds']:
                raise ValueError('clock reversed')
            if requested in ('f s','f w','i s','i w'):
                field = 'nm' if requested[0]=='f' else 'c2'
                intended = 5 if requested[-1]=='w' else -5
                if s[field]-old[field]==-intended:
                    event = 'opposite turn'
        was = self.pending
        self.pending = None
        if s['nm']!=-60:
            action = 'f w' if s['nm'] < -60 else 'f s'
        elif not s['focus']:
            action = 'hold'
        elif s['c2']!=2070:
            action = 'i w' if s['c2'] < 2070 else 'i s'
        elif s['count']==2 and s['complete']:
            if was is None:
                self.pending = now if now is not None else True
                action = 'confirm'
            elif self.mode=='guard' and now<=was:
                raise ValueError('report did not advance')
            else:
                action = 'done'
                self.closed = True
        else:
            action = 'hold'
        if action=='hold':
            self.holds += 1
            if self.holds>5:
                raise ValueError('dwell limit')
        self.previous = s,action
        return dict(action=action, controls=controls(action), state=s, event=event)


if __name__=='__main__':
    policy = Agent()
    for path in sys.argv[1:]:
        print(json.dumps(policy.step(Path(path).read_bytes())))
        if policy.closed:
            break
