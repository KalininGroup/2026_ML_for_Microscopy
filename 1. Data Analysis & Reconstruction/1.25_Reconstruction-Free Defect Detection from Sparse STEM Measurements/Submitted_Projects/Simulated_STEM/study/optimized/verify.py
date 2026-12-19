"""Verify hashes, evidence arithmetic and software behavior in a clean temporary copy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
SOURCE_SHA="dda87769b23d417cfb7a4b32912e4e49a6af221fdcdede4770669037e8523c50"
TIMED_SHA="ae97ec4a91fa9140fea88c568edd7ac8645308efa827d491ad6b63b340556507"


def digest(p):
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"Missing or linked file {p.name}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(directory, manifest="SHA256SUMS", expect=None):
    record=directory/manifest
    if expect is not None and digest(record)!=expect:
        raise ValueError("Kit manifest changed")
    names=set()
    for row in record.read_text().splitlines():
        h,f=row.split("  ",1)
        p=directory/f
        if (not f or Path(f).is_absolute() or ".." in Path(f).parts or f in names
            or not p.resolve().is_relative_to(directory.resolve()) or digest(p)!=h):
            raise ValueError(f"Invalid record or changed content in {f}")
        names.add(f)
    if not names:
        raise ValueError("Empty manifest")
    return names


def run(base,*args,exitcode=0):
    p=subprocess.run([sys.executable,"-IB",*map(str,args)],cwd=base,check=False,
                     text=True,capture_output=True,timeout=110)
    if p.returncode!=exitcode:
        raise RuntimeError(f"{args[0]} returned status {p.returncode}. {p.stderr[-400:]}")
    return p.stdout


def test_cli(base,native):
    lib=["--library","cpu-build"] if native else []
    engine="native" if native else "reference"
    program="source/read_packet.py"
    dest=base/(engine+".json")
    fixture=base/("analytic-"+engine+".npy")
    print(run(base,"exercise.py","--write-demo",fixture,*lib),end="")
    trial=[program,"packet","--input",fixture,"--field-id","1","--arm","both",*lib]
    r=json.loads(run(base,*trial,"--out",dest))
    demo=json.loads(run(base,program,"demo","--arm","both",*lib))
    report=json.loads(dest.read_text())
    assert report["positions"]==209715 and report["backend"]==engine
    assert report["comparison_only"] is True and report["quantitative_authorization"] is False
    assert report["source"]==r["source"]=="packet" and demo["source"]=="demo"
    assert demo["outputs"]==r["outputs"]
    for arm,n in (("direct",132),("completed",131)):
        result=report["outputs"][arm]
        assert result["status"]=="issued" and result["fallback"] is False
        assert result["calls"]["continuous"]==n and len(result["ranked"])==150
        assert result["reported"]==[item[:2] for item in result["ranked"][:n]]
        stripped={k:v for k,v in result.items() if k not in ("ranked","reported")}
        assert stripped==r["outputs"][arm]
    original=digest(dest)
    run(base,*trial,"--out",dest,exitcode=2)
    assert digest(dest)==original
    run(base,program,"packet","--input",fixture,"--field-id","2",*lib,exitcode=2)
    print(f"PASS {engine} demo matches packet replay, field ID mismatch refused, original output protected.")
    return report


def test_batch(base,native,report):
    import numpy as np
    lam="native" if native else "reference"
    lib=["--library","cpu-build"] if native else []
    src=base/("analytic-"+lam+".npy")
    alt=base/("flat "+lam+".npy")
    z=np.load(src,allow_pickle=False)
    z[np.isfinite(z)]=1.
    np.save(alt,z,allow_pickle=False)
    manifest=base/(lam+"-batch.csv")
    out=base/(lam+"-results.jsonl")
    lines="field_id,packet\n1,"+src.name+"\n1,"+alt.name+"\n"
    manifest.write_text(lines,encoding="utf-8-sig")
    cmd=["batch.py","--manifest",manifest,"--arm","both",*lib]
    run(base,*cmd,"--out",out)
    ok,flat=map(json.loads,out.read_text().splitlines())
    assert ok["row"]==1 and flat["row"]==2
    assert ok["measured_positions"]==209715 and ok["backend"]==lam
    for arm in ("direct","completed"):
        ref=report["outputs"][arm]
        test=ok["outputs"][arm]
        assert test["status"]=="issued" and test["count"]==ref["calls"]["continuous"]
        assert [[t["x_px"],t["y_px"],t["score"]] for t in test["sites"]]==ref["ranked"][:test["count"]]
        assert flat["outputs"][arm]["status"]=="withheld"
        assert flat["outputs"][arm]["count"] is None
    before=digest(out)
    bad=base/(lam+"-incomplete.jsonl")
    # Processing a good row then failing a later row must never finalize a partial batch.
    manifest.write_text("field_id,packet\n1,"+src.name+"\n2,"+src.name+"\n")
    run(base,*cmd,"--out",bad,exitcode=2)
    assert not bad.exists() and digest(out)==before
    print("PASS",lam,"batch parity, flat refusals, malformed second packet and no partial output.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--native",action="store_true",help="Also compile C++17 locally and exercise fallback")
    mode.add_argument("--hashes-only",action="store_true",help="No scientific dependencies or compiler needed")
    a=p.parse_args()
    if not __debug__:
        p.error("Enable assertions by removing -O.")
    os.umask(0o077)
    for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS",
                "OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
        os.environ[key]="1"
    files=check(HERE)
    source=check(HERE/"source","SHA256SUMS",SOURCE_SHA)
    timed=check(HERE/"source","TIMED.sha256",TIMED_SHA)
    assert len(source)==14 and len(timed)==11
    assert all("source/"+name in files for name in source|{"SHA256SUMS"})
    print(f"PASS {len(files)} included files, {len(source)} portable and {len(timed)} timed hashes.",flush=True)
    if a.hashes_only:
        return
    with tempfile.TemporaryDirectory(prefix="Reader validation ") as where:
        base=Path(where)/"new copy"
        for f in sorted(files|{"SHA256SUMS"}):
            (base/f).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(HERE/f,base/f)
        assert check(base)==files
        output=run(base,"evidence.py","--review-ms","30")
        assert "54 aggregate rows checked" in output and "-917.47 ms" in output
        print("PASS released evidence arithmetic and review-time example.")
        print(run(base,"source/selftest.py"),end="")
        ref=test_cli(base,False)
        test_batch(base,False,ref)
        if a.native:
            receipt=json.loads(run(base,"source/build_kernel.py","cpu-build"))
            print("Local compiler",receipt["compiler"],receipt["machine"])
            print(run(base,"source/selftest.py","--library","cpu-build"),end="")
            native=test_cli(base,True)
            test_batch(base,True,native)
            example=json.loads(run(base,"fixture_clock.py","--library","cpu-build"))
            assert example["fixture_only"] and example["matching_outputs"]
            assert all(len(q)==4 for q in example["observations"].values())
            print("PASS 16 balanced software calls on the one analytic fixture.")
            for arm in ("direct","completed"):
                x,y=(r["outputs"][arm] for r in (ref,native))
                assert x["calls"]==y["calls"] and x["reported"]==y["reported"]
                assert [t[:2] for t in x["ranked"]]==[t[:2] for t in y["ranked"]]
        print("PASS clean-copy software checks. No study fields or instrument used.")


if __name__=="__main__":
    main()
