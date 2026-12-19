"""One deterministic, order-balanced software demonstration on an analytic field.

The paired study used 48 different simulated fields. These demonstration timings
are specific to a single drawing and cannot reproduce the original sample.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"source"))
import readers20 as reader
import fixture
import numpy as np

ORDERS=("ABDC","BCAD","CDBA","DACB")


def run_once(k,image,accelerator):
    # The measurement sampler alone can access the analytic drawing.
    arm="direct" if k in "AC" else "completed"
    backend=None if k in "AB" else accelerator
    before=time.perf_counter_ns()
    m=reader.prescribed(1)
    z=np.full(reader.SIZE,np.nan,np.float32)
    z[m]=image[m].copy()
    result=reader.read(z,m,arm,backend)
    elapsed=(time.perf_counter_ns()-before)/1e6
    assert result["status"]=="issued" and len(result["ranked"])==150
    assert result["image"][m].tobytes()==z[m].tobytes()
    return result,m,z,elapsed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",required=True,type=Path,
                   help="Trusted C++17 kernel directory compiled locally from source/sparse.cpp")
    args=p.parse_args()
    if not __debug__:
        p.error("Remove -O before benchmarking.")
    assert sorted(a+b for row in ORDERS for a,b in zip(row,row[1:]))==sorted(
        a+b for a in "ABCD" for b in "ABCD" if a!=b)
    os.umask(0o077)
    native=reader.Native(args.library)
    drawing=fixture.field()
    # Pay one warm-up per implementation outside the observations.
    for k in "ABCD":
        _=run_once(k,drawing,native)
    records={k:[] for k in "ABCD"}
    for row in ORDERS:
        stored={}
        for k in row:
            item,m,z,elapsed=run_once(k,drawing,native)
            stored[k]=item
            records[k].append(dict(wall_ms=elapsed,fallback=item["fallback"],
                                   continuous=item["calls"]["continuous"]))
        for a,b in (("A","C"),("B","D")):
            fixture.verify(stored[a],stored[b],m,z)
    print(json.dumps(dict(
        fixture_only=True,parents=1,analytic_drawing=True,measured_positions=209715,
        fresh_mask_per_call=True,hardware_timing=False,
        methods=dict(A="reference direct", B="reference completion",
                     C="compiled direct", D="compiled completion"),
        balanced_orders=ORDERS,observations=records,matching_outputs=True,
        median_ms={k:statistics.median(v["wall_ms"] for v in records[k]) for k in records}),
        indent=2,allow_nan=False))


if __name__=="__main__":
    main()
