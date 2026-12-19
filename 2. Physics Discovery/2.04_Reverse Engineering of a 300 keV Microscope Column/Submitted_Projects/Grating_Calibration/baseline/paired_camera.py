"""Research: repeatable signed deflector responses, using camera images only.
No hidden parameters, ray arrays or scoring code are accessed.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from tem_twin3.column_oracle import ColumnOracle

def centroid_mm(img, px, radius=None):
    im = np.asarray(img)
    if radius:
        y0 = im.shape[0] // 2 - radius
        x0 = im.shape[1] // 2 - radius
        im = im[y0:y0+2*radius, x0:x0+2*radius]
    else:
        y0 = x0 = 0
    sx, sy = im.sum(axis=0, dtype=np.float64), im.sum(axis=1, dtype=np.float64)
    w = sx.sum()
    if w <= 0:
        raise ValueError("empty camera image")
    return np.array([sx @ (np.arange(sx.size)+x0), -sy @ (np.arange(sy.size)+y0)]) * (px*1e3/w)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,choices=(3,7,11),default=3)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    start=time.monotonic()
    col=ColumnOracle("L1",a.seed)
    mag_contexts=[.97,1,1.03]
    names=["image_deflector_upper","image_deflector_lower"]
    da=0.3
    rows=[]
    def shot(ctx,d=None,axis=0,amp=0):
        col.reset()
        col.set_lens("c3_lens",.5)
        col.set_lens("intermediate_lens",ctx)
        if d:
            xy=(amp,0.0) if axis==0 else (0.0,amp)
            col.set_deflector(d,*xy)
        q=col.acquire(exposure_s=.01,binning=2)
        return np.stack((centroid_mm(q["image"],q["pixel_size_m"]),
                         centroid_mm(q["image"],q["pixel_size_m"],128)))
    for level in mag_contexts:
        zero=shot(level)
        for d in names:
            for axis in range(2):
                plus=shot(level,d,axis,da)
                minus=shot(level,d,axis,-da)
                odd_rate=(plus-minus)/(2*da)
                even=((plus+minus)/2)-zero
                row={"intermediate_lens":level,"deflector":d,"axis":"xy"[axis],
                     "plus":plus.tolist(),"minus":minus.tolist(),"zero":zero.tolist(),
                     "odd_mm_per_unit":odd_rate.tolist(),"even_mm":even.tolist()}
                rows.append(row)
                print(f"{level:.2f} {d} {'xy'[axis]}: full={odd_rate[0].round(5)} roi={odd_rate[1].round(5)}",flush=True)
    out={"source":"EDMORE public practice simulator, camera images only",
         "revision":"82263a15a1d7be477c970e7fa24680b154ec2aea","seed":a.seed,
         "context":{"c3":.5,"intermediate":mag_contexts,"binning":2,"exposure_s":.01,"delta_unit":da},
         "centroid_rows":["full_sensor","fixed_256px_central_crop"],"n_exposures":len(rows)*2+len(mag_contexts),
         "elapsed_s":time.monotonic()-start,"results":rows}
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(f"Saved {out['n_exposures']} observations in {out['elapsed_s']:.1f} s",flush=True)

if __name__=="__main__":
    main()
