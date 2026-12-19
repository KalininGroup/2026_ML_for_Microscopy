"""Post hoc. Does the bias bound contain the imposed 10 pm on readings the calibration did not use?
The calibration used Ti x-shifts of 5, 10 and 20 pm in the 3x3 box with Jauch amplitudes at 4 configurations.
Checked here, per seed block and valid thickness: Ti y-shift, the 5x5 box, Abramov amplitudes, and 16 configurations.
These share seeds or scenes with the calibration, so they are a consistency check, not independent validation.
Usage: python -E -B boundcheck.py"""
import sys,json,io,contextlib
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'physics-118'))
with contextlib.redirect_stdout(io.StringIO()):import gates118 as G
import tool118
out={};planes=[0,1,5]
for tag,d,k,pairs,ox in(('Ti y-shift, 3x3, 4 configs','thermal',4,['Tiy10'],'stays'),('Ti x-shift, 5x5 box','box5-thermal',4,['Ti10'],'stays'),('Ti x-shift, Abramov amplitudes','sensitivity',4,['Ti10'],'stays'),
                        ('Ti x-shift, 16 configs','thermal',16,['Ti10'],'stays'),('whole column, 5x5 box','box5-thermal',4,['joint10'],'follows'),('whole column, Abramov amplitudes','sensitivity',4,['joint10'],'follows')):
    g=G.block_table(d,k,pairs)['gain'][pairs[0]];n=hit=0;rows=[]
    for b in range(4):
        for i in planes:
            app=10*g[b,i];r=tool118.bias_bound(app,G.NM[i],ox);ok=r['status']=='calibrated' and r['true_pm'][0]<=10<=r['true_pm'][1];n+=1;hit+=ok;rows.append((G.NM[i],round(float(app),2),r.get('true_pm'),bool(ok)))
    out[tag]=dict(inside=hit,of=n,rows=rows);print('%-34s 10 pm inside the bound in %2d of %2d'%(tag,hit,n))
(here/'boundcheck.json').write_text(json.dumps(out,indent=1,default=float))
