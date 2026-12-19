"""Forecast directly from a completed phase prefix without future frames."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from movie import SHAPE
from guard import forecast

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path,help="finite T x 245 x 246 phase array (.npy, degrees)")
    parser.add_argument("output",type=Path,help="new binary mask (.png)")
    parser.add_argument("--method",default=Path(__file__).with_name("winner.txt").read_text().strip())
    args=parser.parse_args()
    x=np.load(args.prefix,allow_pickle=False)
    if x.shape[1:]!=SHAPE or x.dtype.kind not in "iuf":
        raise ValueError("expected numeric T x 245 x 246")
    t,p=forecast(x.astype("f"),args.method)
    with args.output.open("xb") as f:
        Image.fromarray(p).save(f,format="PNG")
    print("threshold_deg",t,"high_pixels",int(p.sum()))
