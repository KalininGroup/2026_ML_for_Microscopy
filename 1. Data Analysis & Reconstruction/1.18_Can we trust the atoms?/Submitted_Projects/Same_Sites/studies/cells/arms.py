"""Cross the previous strict edge decisions with supplied cell membership. No rescoring."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
def arms():
    key=lock()
    report={}
    for tag in ('unet','starter'):
        dat=npz(base/(tag+'.npz'));lab=npz(base/(tag+'-assign.npz'))
        rankings=npz(repo/f'identity/outputs/bfo/{tag}-ranks.npz')
        original=npz(repo/f'identity/outputs/bfo/{tag}-scoring.npz')
        assert np.array_equal(rankings['cut'],original['cut'])
        rows=[]
        for i,rec in enumerate(get(here/'cells.json')):
            ids=block(lab,'values',i).astype(int)
            inv={int(a):j for j,a in enumerate(ids[:,0])if a>=0}
            units=rec['vertices']
            arms={tuple(sorted([cell[4],corner]))for cell in units for corner in cell[:4]}
            assert len(arms)==4*len(units)
            e=block(dat,'e',i)
            a,b=rankings['cut'][i:i+2]
            for j in range(a,b):
                k=rankings['k'][j]
                if rankings['pixels'][j]>(b-a+1)//2:continue
                pair=tuple(sorted(inv.get(int(v),-1)for v in e[k]))
                assert (min(pair)>=0)==original['sites'][j]
                arm=pair in arms
                exact=bool(original['same'][j])
                ok=exact and abs(original['smerr'][j])<=.5
                rows.append(dict(image=rec['image_id'],group=rec['group'],edge=int(k),assigned=int(min(pair)>=0),
                    strict=int(original['adjacent'][j]),in_cell=int(arm),stable=int(exact),within_half=int(ok)))
        report[tag]=rows
        table(out/(tag+'-arms.csv'),rows)
    return report
