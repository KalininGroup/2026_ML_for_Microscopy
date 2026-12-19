"""Reacquire visible labels and use settled physical feedback for every correction."""
import json
import sys
import time
from pathlib import Path
import operator_agent as old
from anchored import read_goals, row_y
from reader import physical_focus

class Operator(old.Operator):
    def stable(self,label,read,predicate,limit=100):
        previous=None
        since=None
        def settled(im):
            nonlocal previous,since
            value=read(im)
            now=time.monotonic()
            if value!=previous or since is None:
                previous,since=value,now
            return {'value':value,'steady_s':round(now-since,2)}
        item=self.wait(label,settled,lambda r:predicate(r['value']) and r['steady_s']>=1.2,limit)
        return item['value']

    def row(self,name):
        return self.stable(name.lower()+'-row',lambda im:row_y(im,name),lambda v:v is not None and abs(v-{'FOCUS':260,'INTENSITY':216}[name])<=1)

    def focus(self,y,label,test=lambda v:True):
        def read(im):
            pos=row_y(im,'FOCUS')
            return None if pos is None else physical_focus(im,pos)
        return self.stable(label,read,lambda v:v is not None and test(v))

    def move_focus(self,y,before,after):
        for attempt in range(5):
            def read(im):
                pos=row_y(im,'FOCUS')
                return (pos,physical_focus(im,pos)) if pos is not None else (None,None)
            pos,value=self.stable('measured-focus',read,lambda p:p[1] is not None)
            if value==after:
                return value
            count=round(abs(after-value)/5)
            if not 1<=count<=80:
                raise ValueError(f'Unexpected measured correction {value} to {after}')
            self.click('Correct from signed physical readback',89 if after<value else 109,pos,count)
            # Wait for a response before diagnosing an incomplete burst.
            try:
                self.focus(pos,'focus-readback',lambda v:v==after)
            except RuntimeError as err:
                if 'timed out' not in str(err):
                    raise
                # The next iteration locates the control and measures the residual.
                self.log(reason='Target readback timed out; inspect actual row and residual')
        raise RuntimeError(f'Visible readback did not reach {after}')

    def read_report(self,label,predicate):
        if label=='wrong-turn':
            # Crossing the target during setup can latch the first goal.
            predicate=lambda r:r['goals'] in (0,1)
        return super().read_report(label,predicate)

if __name__=='__main__':
    old.report=read_goals
    def current_focus(im,unused_y):
        y=row_y(im,'FOCUS')
        return None if y is None else physical_focus(im,y)
    old.physical_focus=current_focus
    mode,out,offset=sys.argv[1:]
    op=Operator(Path(out))
    try:
        result=op.run('candidate',int(offset))
        status='verified' if result.get('confirmed') else 'unverified'
    except Exception as exc:
        result=dict(error=str(exc))
        status='failed'
    (op.folder/'result.json').write_text(json.dumps(dict(mode=mode,status=status,result=result),indent=2))
    print(status,result,flush=True)
    sys.exit(status=='failed')
