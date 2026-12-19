"""Operate only the visible UCF gold lab through keyboard and pointer input."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from desk import capture
from reader import confirmed, panel_row, physical_focus, recognize, report

class Operator:
    def __init__(self, folder):
        if not os.environ.get('TEM_DISPLAY') or os.environ['TEM_DISPLAY'] != os.environ.get('DISPLAY'):
            raise RuntimeError('Start the virtual lab through run.sh on a dedicated display')
        self.folder=folder
        self.start=time.monotonic()
        self.index=0

    def log(self, **row):
        row['seconds']=round(time.monotonic()-self.start,2)
        with (self.folder/'actions.jsonl').open('a') as f:
            print(json.dumps(row), file=f)
        print(row,flush=True)

    def act(self, reason, *args):
        self.log(reason=reason, control=list(args))
        subprocess.run(["xdotool",*map(str,args)],check=True)

    def click(self, reason,x,y,count=1):
        self.act(reason,'mousemove',x,y,'click','--repeat',count,'--delay',180,1)

    def wait(self,label,read,accept=bool,limit=150):
        end=time.monotonic()+limit
        while True:
            image=capture()
            data=read(image)
            ok=accept(data)
            if ok or time.monotonic()>=end:
                frame=f'{self.index:02}-{label}.png'
                self.index+=1
                image.save(self.folder/frame)
                self.log(label=label,frame=frame,observation=data,accepted=ok)
                if not ok:
                    raise RuntimeError(f'Visible condition timed out: {label}')
                return data
            time.sleep(.65)

    def row(self,name):
        expected = {"INTENSITY":216, "FOCUS":260}[name]
        return self.wait(name.lower()+'-row',lambda im:panel_row(im,name),
                         lambda y:y is not None and abs(y-expected)<=1)

    def focus(self,y,label,test=lambda v:True):
        return self.wait(label,lambda im:physical_focus(im,y),lambda v:v is not None and test(v))

    def read_report(self,label,predicate):
        return self.wait(label,report,lambda v:v['focus_goal'] and v['alpha_max'] and predicate(v))

    def scroll(self,direction,n):
        self.act('Scroll control list to the requested row','mousemove',215,330,'click','--repeat',n,'--delay',80,direction)

    def open(self):
        # The small question mark opens the toolbar. Verify the desk is drawn
        # using its two differently colored pads and the bright camera image.
        def desk_visible(im):
            import numpy as np
            camera=np.asarray(im.crop((938,195,1037,273)).convert('L'))
            return bool(camera.std()>10 and camera.mean()>45 and
                        im.getpixel((1120,516))[0]>im.getpixel((1120,516))[2]+15)
        self.wait('fresh-desk',desk_visible,limit=180)
        self.click('Open visible help and operator toolbar',1259,18)
        self.wait('toolbar',lambda im:recognize(im,(918,13,1214,43),7),lambda s:'Report' in s)
        # Open the control panel first so the simulator places the report
        # below it. Read both labels before any microscope adjustment.
        self.click('Open the numeric control panel',952,26)
        self.row('INTENSITY')
        self.click('Read the independent session report',1133,26)
        target=self.read_report('reset-goals',lambda r:r['goals']==0)
        if target['focus_goal']!=[-60,20] or target['alpha_max']!=0.1:
            raise RuntimeError('Unexpected goal at reset')
        self.scroll(5,20)
        y=self.row('FOCUS')
        return y,target['focus_goal'][0]

    def move_focus(self,y,before,after):
        count=round(abs(after-before)/5)
        if count:
            self.click('Move measured focus toward the requested value',89 if after<before else 109,y,count)
        return self.focus(y,'focus-readback',lambda v:abs(v-after)<.05)

    def run(self,mode,offset):
        y,target=self.open()
        initial=self.focus(y,'reset-focus')
        if offset:
            self.move_focus(y,initial,initial+offset)
            initial=self.focus(y,'challenge-start')
        if mode=='baseline':
            # Fixed non-adaptive branch of the staged feedback.trial: F, W*25,
            # W*25. Use its inter-key timing. Read the report already on screen.
            self.act('Bind FOCUS using its labeled key','key','f')
            for i in range(2):
                self.act('Fixed baseline positive burst','key','--repeat',25,'--delay',60,'w')
                time.sleep(2.5)
            self.focus(y,'baseline-response',lambda v:v>initial)
            time.sleep(6)
            self.focus(y,'baseline-final')
            return self.read_report('baseline-report',lambda r:r['goals'] is not None)
        wrong=initial+5 if initial>=target else initial-5
        self.move_focus(y,initial,wrong)
        self.read_report('wrong-turn',lambda r:r['goals']==0)
        self.move_focus(y,wrong,target)
        self.read_report('focus-recovered',lambda r:r['goals'] in (1,2))
        self.scroll(4,24)
        iy=self.row('INTENSITY')
        def intensity(im):
            s=recognize(im,(139,iy-10,246,iy+11),7)
            m=re.search(r'(\d+\.\d+)\s*/\s*m',s)
            return float(m[1]) if m else None
        original=self.wait('initial-intensity',intensity,lambda v:v is not None)
        # Sample in both directions around the measured starting setting.
        # Stop on the report. Require a changed numeric setting between probes.
        for direction,count in [(1,2),(1,5),(1,10),(-1,20),(-1,10),(-1,15),(1,50)]:
            current=report(capture())
            if current['goals']==2:
                break
            before=self.wait('intensity-before',intensity,lambda v:v is not None)
            self.click('Spread the beam and check the coherence goal',127 if direction>0 else 106,iy,count)
            self.wait('intensity-response',intensity,lambda v:v is not None and direction*(v-before)>0)
            time.sleep(2)
        self.read_report('coherence-report',lambda r:r['goals']==2)
        self.scroll(5,24)
        y=self.row('FOCUS')
        def observation(im):
            r=report(im)
            v=physical_focus(im,y)
            return dict(report=r,focus_nm=v,confirmed=confirmed(r,v))
        self.wait('joint-confirmation',observation,lambda v:v['confirmed'])
        # Directly challenge the latched report and recover for the final shot.
        self.move_focus(y,target,target+30)
        self.wait('stale-challenge',observation,lambda v:v['focus_nm']==target+30 and not v['confirmed'])
        self.move_focus(y,target+30,target)
        self.wait('restored',observation,lambda v:v['confirmed'])
        time.sleep(2)
        return self.wait('final-confirmation',observation,lambda v:v['confirmed'])

if __name__=='__main__':
    mode,out,offset=sys.argv[1:]
    op=Operator(Path(out))
    try:
        result=op.run(mode,int(offset))
        status='verified' if result.get('confirmed') else 'unverified'
    except Exception as exc:
        result=dict(error=str(exc))
        status='failed'
    (op.folder/'result.json').write_text(json.dumps(dict(mode=mode,status=status,result=result),indent=2))
    print(status,result,flush=True)
    sys.exit(status=='failed')
