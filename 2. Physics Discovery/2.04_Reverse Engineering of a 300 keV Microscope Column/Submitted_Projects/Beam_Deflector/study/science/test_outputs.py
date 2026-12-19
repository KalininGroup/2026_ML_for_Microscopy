"""Verify read-only defaults and fresh-directory exports in disposable folders only."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent


def require(check,reason):
    if not check:
        raise RuntimeError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(path, args, rc, folder):
    run=subprocess.run([sys.executable, "-IB", str(ROOT/path), *map(str,args)],cwd=folder,
                       capture_output=True,text=True)
    require(run.returncode==rc, f"{path} expected exit {rc}, got {run.returncode}: {run.stderr[-300:]}")


def check(path,option,files,work,exact):
    output=work/(path.split(".")[0]+"-output")
    shipped=ROOT/("figures" if path=="rebuild.py" else "data")
    before={name:digest(shipped/name) for name in files}
    # A missing option value cannot fall back to a default write location.
    command(path,[option],2,work)
    command(path,[],2 if path=="rebuild.py" else 0,work)
    empty=work/(path+"-empty")
    empty.mkdir()
    command(path,[option,empty],2,work)
    require(not any(empty.iterdir()),"Existing empty folder was modified")
    command(path,[option,output],0,work)
    require({f.name for f in output.iterdir()}==set(files),f"Unexpected exported files from {path}")
    generated={f.name:digest(f) for f in output.iterdir()}
    if path!="rebuild.py" or exact:
        require(generated==before, f"Output bytes differ for {path}")
    else:
        for f in output.iterdir():
            if f.suffix==".png":
                head=f.read_bytes()[:24]
                require(head[:8]==b"\x89PNG\r\n\x1a\n" and int.from_bytes(head[16:20],"big")==2400 and
                        int.from_bytes(head[20:24],"big")==1350,"Unexpected PNG")
            elif f.suffix==".svg":
                require(b"<svg" in f.read_bytes()[:1024],"Unexpected SVG")
    (output/"marker").write_bytes(b"preserve")
    command(path,[option,output],2,work)
    require((output/"marker").read_bytes()==b"preserve","Output marker changed")
    require(all(digest(output/name)==generated[name] for name in files),"Existing exports changed")
    require(all(digest(shipped/name)==before[name] for name in files),"Shipped assets changed")
    print(f"PASS | {path}: {len(files)} outputs, missing value rejected, empty/used folders refused")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables-only",action="store_true",help="Test both aggregate exporters without Matplotlib")
    p.add_argument("--exact",action="store_true",help="Require exact plot bytes on the original library versions")
    opt=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="geometry-science-check-") as folder:
        root=Path(folder)
        check("verify.py","--write-derived",("comparisons.csv","contrasts.csv"),root,opt.exact)
        check("check63.py","--write-derived",("effects63.csv","reliability63.csv"),root,opt.exact)
        if not opt.tables_only:
            files=[base+"."+suffix for base in ("height","score_comparison","precision","optical_path",
                  "paired63","reliability63") for suffix in ("png","svg")]
            check("rebuild.py","--output",files,root,opt.exact)


if __name__=="__main__":
    main()
