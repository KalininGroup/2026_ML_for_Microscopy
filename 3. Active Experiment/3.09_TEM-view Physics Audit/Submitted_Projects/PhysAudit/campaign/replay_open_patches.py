"""Reissue the two successful Stage B edits against disposable git archives. No inference."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile

from mic3.scientist.bench import digest
from mic3.validator.fix import export, replacement, test_edit
from mic3.validator.gate import authorize
from mic3.validator.replay import require

ROOT=Path("results/validator")
def check(job):
    issue,trial,name=job
    folder=ROOT/"locks"/issue
    proof=authorize(ROOT,folder)
    receipt=json.loads((folder/(trial+".json")).read_text())
    require(receipt.pop("sha256")==digest(receipt) and receipt["lock"]==digest(proof),"Changed receipt")
    final=receipt["turns"][-1]
    require(final["result"]["passed"],"Unsuccessful candidate")
    with tempfile.TemporaryDirectory() as work:
        root=Path(work).resolve()/"pin"
        export(root)
        diff=replacement(root,final["request"])
        require(diff==final["result"]["diff"]==(folder/(name+".patch")).read_text(),"Diff changed")
        result=test_edit(root,diff,proof)
        require(result.get("passed"),str(result))
        print(issue,"FAIL → PASS",proof["before"]["metric"],result["metric"],"107 controls",flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(check,[("01","fix","candidate"),("02","expanded","expanded")]))
