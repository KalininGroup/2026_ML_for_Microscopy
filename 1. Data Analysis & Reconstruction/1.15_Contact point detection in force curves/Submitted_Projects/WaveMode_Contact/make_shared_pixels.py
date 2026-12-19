"""Produce a private common-pixel request without expert annotations."""
import argparse
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument("manifest",type=Path)
p.add_argument("--output",type=Path,default=Path("round2_shared_test_pixels.csv"))
a=p.parse_args()
m=pd.read_csv(a.manifest)
assert m.blind_id.is_unique and not m.duplicated(["filename","y_pixel","x_pixel"]).any()
m[["blind_id","filename","y_pixel","x_pixel"]].rename(columns={"blind_id":"Curve ID","filename":"NHF filename","y_pixel":"row","x_pixel":"col"}).to_csv(a.output,index=False)
print("Private pixel request written to",a.output)
