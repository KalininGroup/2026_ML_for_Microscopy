"""Read several compatible 20% packets in one process, retaining each field's own result."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parent


def read_npy(path,np):
    if path.is_symlink() or path.suffix.lower()!=".npy" or not path.is_file() or path.stat().st_size>5_000_000:
        raise ValueError("Expected an ordinary .npy packet under 5 MB.")
    with path.open("rb") as f:
        if f.read(6)!=b"\x93NUMPY":
            raise ValueError("Expected a NumPy array.")
        f.seek(0)
        z=np.load(f,allow_pickle=False,max_header_size=4096)
        if f.read(1):
            raise ValueError("Unexpected data following the one packet.")
    return z


def inputs(manifest):
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Expected a local CSV file.")
    parent=manifest.parent.resolve()
    with manifest.open(newline="",encoding="utf-8-sig") as f:
        src=csv.reader(f,strict=True)
        if next(src,None)!=["field_id","packet"]:
            raise ValueError("Expected CSV header field_id,packet")
        n=0
        for n,row in enumerate(src,1):
            if len(row)!=2 or not row[0].isascii() or not row[0].isdecimal() or int(row[0])>=2**32:
                raise ValueError(f"Invalid CSV row {n}. Use a 32-bit unsigned field identifier.")
            path=Path(row[1])
            if path.is_absolute() or ".." in path.parts or not (parent/path).resolve().is_relative_to(parent):
                raise ValueError(f"Keep packet {n} under the CSV directory.")
            yield n,int(row[0]),parent/path
        if not n:
            raise ValueError("The manifest contains no packets.")


def process(z,field_id,arms,engine,reader):
    mask=reader.prescribed(field_id)
    measured=None
    output={}
    for arm in arms:
        if measured is None:
            if z.shape!=reader.SIZE or z.dtype.name!="float32":
                raise ValueError("Expected a 1024-square float32 array.")
            measured=hashlib.sha256(z[mask].tobytes()).hexdigest()
        r=reader.read(z,mask,arm,engine)
        if measured!=hashlib.sha256(z[mask].tobytes()).hexdigest():
            raise ArithmeticError("Measured values changed.")
        if r["status"]=="withheld":
            output[arm]=dict(status="withheld",reason=r["reason"],count=None,sites=[])
            continue
        k=r["calls"]["continuous"]
        sites=[dict(x_px=x,y_px=y,score=s) for x,y,s in r["ranked"][:k]]
        assert len(sites)==k and len(r["reported"])==k
        output[arm]=dict(status="issued",count=k,sites=sites,fallback=bool(r["fallback"]))
    return dict(field_id=field_id,percent=20,measured_positions=int(mask.sum()),
                support_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                observed_sha256=measured,
                coordinates="zero-based pixel edges; [row=0,column=0] has center x=0.5, y=0.5",
                rule="continuous",backend="native" if engine else "reference",
                diagnostic_only=True,calibration="synthetic thin-scattering model",outputs=output)


def run(args):
    if args.out.suffix.lower()!=".jsonl" or args.out.exists() or args.out.is_symlink():
        raise ValueError("Choose a new .jsonl output in a private local directory.")
    sys.path.insert(0,str(ROOT))
    import verify
    verify.check(ROOT/"source",expect=verify.SOURCE_SHA)
    verify.check(ROOT/"source","TIMED.sha256",expect=verify.TIMED_SHA)
    sys.path.insert(0,str(ROOT/"source"))
    import readers20 as reader
    import numpy as np
    engine=reader.Native(args.library) if args.library else None
    arms=("direct","completed") if args.arm=="both" else (args.arm,)
    withheld=0
    # A failed batch leaves no final file. Hard linking creates an exclusive
    # directory entry atomically on local filesystems that support hard links.
    with tempfile.TemporaryDirectory(prefix=".packet-stage-",dir=args.out.parent) as d:
        staged=Path(d)/"partial.jsonl"
        with staged.open("x",encoding="utf8") as dest:
            for n,field_id,path in inputs(args.manifest):
                try:
                    item=process(read_npy(path,np),field_id,arms,engine,reader)
                except (ValueError, ArithmeticError, OSError, EOFError) as e:
                    raise ValueError(f"Packet {n} is invalid. {e}") from e
                withheld+=sum(r["status"]=="withheld" for r in item["outputs"].values())
                report=dict(schema="sparse-stem-batch-v1",row=n,**item)
                print(json.dumps(report,allow_nan=False,separators=(",",":")),file=dest)
        os.link(staged,args.out)
    print(f"Processed {n} rows. Withheld {withheld} of {n*len(arms)} requested reader outputs.")
    print("Diagnostic only. A valid empty list cannot establish absence of defects.")


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--manifest",required=True,type=Path,help="CSV with field_id,packet and relative .npy paths")
    p.add_argument("--out",required=True,type=Path,help="New private JSON Lines file")
    p.add_argument("--arm",choices=("direct","completed","both"),default="direct")
    p.add_argument("--library",type=Path,help="Trusted local build directory. Omit for the Python reference.")
    if not __debug__:
        p.error("Run without -O.")
    os.umask(0o077)
    try:
        run(p.parse_args())
    except (OSError,ValueError,RuntimeError,ArithmeticError,AssertionError,csv.Error,KeyError) as e:
        p.error(str(e) or "Numerical or integrity failure.")


if __name__=="__main__":
    main()
