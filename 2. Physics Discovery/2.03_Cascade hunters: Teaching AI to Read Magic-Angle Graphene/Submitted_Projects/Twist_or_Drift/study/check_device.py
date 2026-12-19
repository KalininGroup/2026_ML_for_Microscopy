"""Minimal parity check against the two measured registrations."""
from device_registration import Pair,PAIRS,check_measurements,write
from pathlib import Path
import argparse
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    res={}
    for key in PAIRS:
        res[key]=check_measurements(Pair(key),[0,1,2,3],a.features)
        print(key,res[key],flush=True)
    write(a.out,res)
