"""Deterministic test topography, timing and two separate programmes. No forward solve."""
from pathlib import Path
import csv, argparse
import numpy as np

def surface():
    """A synthetic calibration surface: modulated terraces, elliptical deposits and pits, in nm."""
    yy,xx = np.indices((288,288),dtype=float)
    x=(xx-143.5)*16
    y=(yy-143.5)*16
    h=2.4*np.tanh((y-.33*x+96*np.sin(x/355)+86)/58)
    h+=.36*np.sin(x/185)*np.cos(y/155)+.22*np.sin(y/49)+.17*np.cos((x+.8*y)/39)
    for j in range(-4,5):
        for i in range(-4,5):
            code=(11*i+5*j+2*i*j)%17
            if code in (0,4,13):continue
            a=310*i+51*np.sin(1.9*j+.4*i)
            b=302*j+39*np.cos(1.4*i+.7*j)
            t=.31*code
            u=(x-a)*np.cos(t)+(y-b)*np.sin(t)
            v=-(x-a)*np.sin(t)+(y-b)*np.cos(t)
            sx=48+5*(code%7)
            sy=39+4*(code%4)
            high=(5.5+1.8*(code%5))*(-.68 if code in (2,9,11,14) else 1)
            h+=high*np.exp(-.5*((u/sx)**2+(v/sy)**2))
    return h.astype('<f8')

def export(where):
    where.mkdir(parents=True,exist_ok=False)
    with (where/'surface.npy').open('xb') as f:
        np.save(f,surface(),allow_pickle=False)
    with (where/'raster.csv').open('x',newline='',encoding='ascii') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['row','column','time_s','x_nm','y_nm'])
        for y in range(128):
            for x in range(128):
                t=96+1.25*y+1.05*(x+.5)/128
                out.writerow([y,x,f'{t:.10f}',16*x-1016,16*y-1016])
    for label,end in (('A',112),('B',160)):
        with (where/(label+'.csv')).open('x',newline='',encoding='ascii') as f:
            out=csv.writer(f,lineterminator='\n')
            out.writerow(['time_s','stage_rise_K'])
            out.writerows([[0,0],[48,10],[end,10],[end+72,0],[256,0]])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',type=Path,required=True,help='new folder')
    export(p.parse_args().out)
