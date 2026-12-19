"""Sensitivity arm (Abramov amplitudes) and the exploratory 16-configuration check. No abTEM. Usage: python -E -B extra118.py"""
import json
from pathlib import Path
import numpy as np
import gates118 as G
here=Path(__file__).resolve().parent;out={}
def line(l,v):print('  %-26s'%l+''.join('%8.3f'%x for x in v))
print('thickness nm              '+''.join('%8.1f'%t for t in G.NM))
P=['Ti10','joint10'];prim=G.block_table('thermal',4,P)
for tag,d,k in(('SENSITIVITY, Abramov amplitudes, 4 configs','sensitivity',4),('PRIMARY at 16 configs (exploratory)','thermal',16)):
    t=G.block_table(d,k,P);print(tag);out[tag]={}
    for p in P:
        m,se,lo,hi=G.stats(t['gain'][p]);pm=G.stats(prim['gain'][p])[0];line(p+' gain',m);line(p+' se',se);line(p+' lo',lo);line(p+' hi',hi);line(p+' minus primary k=4',m-pm)
        out[tag][p]=dict(mean=m.tolist(),se=se.tolist(),lo=lo.tolist(),hi=hi.tolist(),minus_primary=(m-pm).tolist())
    line('null block sd pm (x)',t['null'].std(0,ddof=1)[:,0]);line('null mean pm (x)',t['null'].mean(0)[:,0])
m8=G.stats(G.block_table('thermal',8,P)['gain']['Ti10'])[0];m16=np.array(out['PRIMARY at 16 configs (exploratory)']['Ti10']['mean']);m4=G.stats(prim['gain']['Ti10'])[0]
print('Ti-only 10 pm by configurations per block');line('4',m4);line('8',m8);line('16',m16);line('16 minus 8',m16-m8)
out['Ti10_by_configs']={'4':m4.tolist(),'8':m8.tolist(),'16':m16.tolist()}
(here/'extra.json').write_text(json.dumps(out,indent=1))
