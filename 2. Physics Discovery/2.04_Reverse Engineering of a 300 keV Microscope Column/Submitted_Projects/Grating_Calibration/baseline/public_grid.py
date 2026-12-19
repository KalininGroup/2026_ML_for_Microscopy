"""Read only the camera of the public practice simulator across the 13-setting design."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from tem_twin3.column_oracle import ColumnOracle
from tem_twin3.column_oracle.identifiability import default_design

def angle90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, choices=(3,7,11), default=3)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    args=ap.parse_args()
    spec=importlib.util.spec_from_file_location("public_author_quickstart",args.repo/"challenges/column-reverse-engineering/examples/quickstart.py")
    assert spec and spec.loader
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    oracle=ColumnOracle("L1",args.seed)
    rows=[]
    start=time.monotonic()
    for i,setting in enumerate(default_design("L1",rich=False)):
        oracle.reset()
        oracle.set_lens("c3_lens",.5)
        for name,val in setting["lens"].items():
            oracle.set_lens(name,val)
        for name,xy in setting["deflector"].items():
            oracle.set_deflector(name,*xy)
        shot=oracle.acquire(exposure_s=.01,binning=2)
        image=shot["image"]
        px=shot["pixel_size_m"]
        c0,c1=np.array(image.shape)//2
        roi=image[c0-128:c0+128,c1-128:c1+128]
        pitch,angle=helper.grating_period(roi,px,pad=4)
        m=pitch/helper.GRATING_PERIOD_M
        if not np.isfinite(m) or m <= 0:
            raise ValueError(f"nonphysical magnification at setting {i}")
        row={"setting_id":i,"settings":setting,"mag":float(m),"raw_angle_deg":float(angle),
             "rotation_rad_mod90":float(angle90(np.deg2rad(angle))),
             "pixelsize_m":float(px),"sum_counts":int(roi.sum(dtype=np.uint64))}
        rows.append(row)
        print(f"{i}: magnitude={m:.3f} rot mod90={np.rad2deg(row['rotation_rad_mod90']):.3f}°, n={row['sum_counts']}",flush=True)
    args.output.write_text(json.dumps({"revision":"82263a15a1d7be477c970e7fa24680b154ec2aea",
        "source":"public practice simulator camera image, no truth or ray data",
        "seed":args.seed,"c3":.5, "binning":2,"exposure_s":.01,"fft_pad":4,
        "n_exposures":len(rows),"elapsed_s":time.monotonic()-start,"results":rows},indent=2)+"\n")
if __name__=="__main__":
    main()
