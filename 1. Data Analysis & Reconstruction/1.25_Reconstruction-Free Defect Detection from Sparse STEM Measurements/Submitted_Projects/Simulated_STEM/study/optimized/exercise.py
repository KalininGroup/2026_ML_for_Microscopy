"""Use only the deterministic analytic fixture. No calibrated test fields or images."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

SOURCE=Path(__file__).resolve().parent/"source"
sys.path.insert(0,str(SOURCE))
import readers20 as reader
import fixture
import numpy as np
import scipy


def rejects(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("Invalid numerical input or receipt accepted.")


def malformed(z, mask, engine):
    """Exercise both validation paths before registration."""
    bad = [
        (z, reader.prescribed(2)),
        (np.asfortranarray(z), mask),
        (z.astype(np.float64), mask),
        (z[:, :-1], mask),
        (z, mask.astype(np.int8)),
        (z, np.asfortranarray(mask)),
    ]
    first = int(np.flatnonzero(mask)[0])
    hole = int(np.flatnonzero(~mask)[0])
    for pos, v in ((first, np.nan), (first, np.inf), (hole, 0.)):
        candidate=z.copy()
        candidate.flat[pos]=v
        bad.append((candidate, mask))
    for arm in ("direct","completed"):
        for image, support in bad:
            rejects(lambda:reader.read(image,support,arm,engine))
    for key in (-1,2**32,True,1.0):
        rejects(lambda:reader.prescribed(key))
    print("PASS",2*len(bad),"invalid packet checks and 4 invalid identifier checks.")


class Fault:
    """Inject a deterministic fault after native scoring to exercise the full fallback."""
    def __init__(self, engine, kind):
        self.engine=engine
        self.kind=kind
        self.called=0

    def score(self, z, mask, registration, dense):
        self.called+=1
        score, image=self.engine.score(z,mask,registration,dense)
        if self.kind=="error":
            raise ArithmeticError("Fixture-only unsupported condition")
        score=score.copy()
        if self.kind=="tie":
            score[0]=score[1]
        elif self.kind=="invalid":
            score[0]=np.nan
        else:
            raise AssertionError("Unknown injected fault")
        return score,image


def fallbacks(z,mask,engine):
    before=z.tobytes()
    for arm in ("direct","completed"):
        a=reader.read(z,mask,arm)
        for kind in ("tie","invalid","error"):
            injected=Fault(engine,kind)
            b=reader.read(z,mask,arm,injected)
            assert injected.called==1 and b["status"]=="issued" and b["fallback"] is True
            fixture.verify(a,b,mask,z)
            assert b["ranked"]==a["ranked"] and np.array_equal(a["scores"],b["scores"])
    assert z.tobytes()==before
    print("PASS 6 full reference fallbacks after a tie, nonfinite score or arithmetic error.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write-demo",type=Path,required=True,help="New local .npy file for field ID 1")
    p.add_argument("--library",type=Path,help="Optional trusted local compilation directory")
    args=p.parse_args()
    if not __debug__:
        p.error("Run without -O.")
    if args.write_demo.suffix != ".npy":
        p.error("Use a new path with a .npy extension.")
    if args.write_demo.exists() or args.write_demo.is_symlink():
        p.error("Output already exists.")
    os.umask(0o077)
    engine=reader.Native(args.library) if args.library else None
    print("Python",sys.version.split()[0],"NumPy",np.__version__,"SciPy",scipy.__version__)
    if (np.__version__,scipy.__version__) != ("2.3.5","1.17.0"):
        print("Dependency versions differ from the measured setup.")
    z,mask=fixture.packet()
    assert int(mask.sum())==209715 and np.array_equal(mask,reader.prescribed(1))
    assert np.isnan(z[~mask]).all()
    malformed(z,mask,engine)
    if engine:
        fallbacks(z,mask,engine)
        # The original build remains intact. A changed receipt in a new directory
        # must be refused before the loader can touch the untrusted copy.
        with tempfile.TemporaryDirectory(prefix="invalid receipt ") as where:
            dest=Path(where)
            shutil.copyfile(args.library/"reader.bin",dest/"reader.bin")
            m=json.loads((args.library/"kernel.json").read_text())
            m["binary_sha256"]="0"*64
            (dest/"kernel.json").write_text(json.dumps(m))
            rejects(lambda:reader.Native(dest))
        print("PASS inconsistent local binary receipt refused.")
    with args.write_demo.open("xb") as f:
        np.save(f,z,allow_pickle=False)
    print("Created analytic fixture for field ID 1. No scientific reference labels.")


if __name__=="__main__":
    main()
