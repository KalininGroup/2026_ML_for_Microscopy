"""Inventory and negative controls for the standalone, offline review. Run with -I -B."""
from pathlib import Path
from copy import deepcopy
import hashlib, json, sys

ROOT = Path(__file__).resolve().parent

def check(value, message):
    if not value:
        raise RuntimeError(message)

def inventory():
    pins = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text("ascii").splitlines():
        digest, rel = line.split("  ", 1)
        file = (ROOT / rel).resolve()
        check(rel not in pins and file.is_relative_to(ROOT) and file.is_file(), "Bad file or duplicate " + rel)
        check(hashlib.sha256(file.read_bytes()).hexdigest() == digest, "File differs " + rel)
        pins[rel] = digest
    names = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p != ROOT / "SHA256SUMS.txt"}
    check(set(pins) == names, "Different inventory. Check an unmodified copy before adding files.")
    print("Verified", len(pins), "files in the method folder.")

def main():
    inventory()
    if sys.argv[1:] == ["--inventory"]:
        return
    check(len(sys.argv)==1, "Use check.py or check.py --inventory")
    sys.path.insert(0, str(ROOT))
    import review
    row = review.load("exam")[11]
    route = review.load("route")[12]
    shown = review.observe(row)[0]
    ids = {x[0] for x in shown}
    check(row[0]=="F012" and route[0]=="F013" and len(ids)==30, "Example ID or eligibility mismatch")
    result, data, boxes, reference = review.evaluate("exam",row)
    check(result["feasible"]==[15,17], "Lost alternatives")
    copies = [int(review.overlap(boxes[k],reference).sum()) for k in (14,23,7,15,17)]
    check(copies==[193,162,118,214,215],"Common area mismatch")
    changed = review.evaluate("route",route)[0]
    check(changed["methods"]["plain"]["n"]==0 and changed["methods"]["guided"]["n"]==1,"Route changed")
    failures = []
    def denied(label, thunk, message):
        try:
            thunk()
        except ValueError as e:
            check(message in str(e), "Unrelated failure in " + label)
            failures.append(label)
        else:
            raise RuntimeError("Accepted changed input " + label)
    for pattern, expected in (([14,14,7],"Repeated site"), ([14,None,7],"Empty slots go last"),
                              ([14,True,7],"Site is not eligible"), ([14,23,99],"Site is not eligible"),
                              ([14,23],"Three slots")):
        c=deepcopy(row[2])
        c["guided"]=pattern
        denied(str(pattern),lambda:review.validate("exam",c,ids),expected)
    bad=deepcopy(row)
    bad[2]["guided"]=[23,14,7]
    denied("order",lambda:review.evaluate("exam",bad),"route changed")
    bad=deepcopy(route)
    bad[2]["guided"]=[27,1,16]
    denied("spent",lambda:review.evaluate("route",bad),"Spent visit")
    bad=deepcopy(row)
    bad[1]["pcg64"].pop()
    denied("stream",lambda:review.observe(bad),"Invalid stream list")
    bad=deepcopy(row)
    bad[3]["survey"]="0"*64
    denied("survey",lambda:review.observe(bad),"survey changed")
    bad=deepcopy(route)
    bad[3]["observations"]="0"*64
    denied("readback",lambda:review.evaluate("route",bad),"observations changed")
    denied("duplicate",lambda:json.loads('{"a":1,"a":2}',object_pairs_hook=review.unique),"Repeated JSON key")
    print("F012 common pixels", copies)
    print("Verified retained visits in F013 and rejected",len(failures),"invalid inputs.")

if __name__=="__main__":
    main()
