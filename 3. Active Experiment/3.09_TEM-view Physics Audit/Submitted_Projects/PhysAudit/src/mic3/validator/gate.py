"""Independent post-discovery validation. No source access. Fail closed on unfamiliar claims."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from mic3.instrument.client import Instrument
from mic3.physics import focal_spread_A
from mic3.scientist.bench import digest
from mic3.scientist.run import record
from .discover import PIN, candidates
from .replay import require, verify
from .sandbox import Meter, execute


def read_submission(trace, number):
    verify(trace)
    run = json.loads(trace.read_text())
    require(1<=number<=len(run["turns"]),"Invalid turn")
    t = run["turns"][number-1]
    require(t["request"]["action"]=="submit_finding" and t["result"].get("reproduced"),
            "No reproduced discrepancy")
    reg = candidates(run)[t["request"]["hypothesis_id"]]["request"]
    return run, t, reg


def replay_metric(code, counterfactual=False):
    """Run unchanged analysis on the physical readback or a one-variable control."""
    meter = Meter(limit=60, oracle_limit=6, allow_diff_oracle=True)
    changes = []
    rng = np.random.default_rng(20261216)
    with Instrument() as inst:
        def broker(name,args,kwargs):
            result = meter.call(inst.tem,name,args,kwargs)
            if name=="acquire" and counterfactual=="counting":
                import base64
                s = inst.state()
                if s["mode"]=="tem" and s["clarity"]=="real":
                    image = result["arrays"]["image"]
                    data = np.frombuffer(base64.b64decode(image["raw"]),dtype=image["dtype"])
                    count = s["dose"]*result["meta"]["calibration"]["pixel_A"]**2
                    require(count>0 and data.size>=1600 and np.ptp(data)>0,"Invalid exposure")
                    noisy = (rng.poisson(np.maximum(data,0)*count)/count).astype(data.dtype)
                    image["raw"] = base64.b64encode(noisy.tobytes()).decode()
                    changes.append(dict(dose=s["dose"],incident_per_pixel=count))
            elif name=="acquire" and counterfactual:
                p, s = inst.profile(), inst.state()
                optics = result["meta"]["optics"]
                expected = focal_spread_A(p["Cc"],p["dE"],s["kV"],p["dVV"],p["dII"])
                if p["dII"]>0 and abs(optics["focal_spread_A"]-expected)>.01:
                    changes.append(dict(kV=s["kV"],current=p["dII"],reported_A=optics["focal_spread_A"],
                                        calculated_A=expected))
                optics["focal_spread_A"] = expected
            return result
        r = execute(code,broker,timeout=150,memory_mb=3072,cpu_s=45)
    require(not r.get("error") and meter.used and "metric" in r, "Fresh run failed")
    return dict(metric=r["metric"],stdout=r["stdout"],acquisitions=meter.used,changes=changes)


def validate(trace, number, issue):
    require(issue in ("01","02"),"No independent validator for this issue")
    run,t,reg = read_submission(trace, number)
    code = t["request"]["repro_code"]
    reference = t["result"]["metric"]
    tol = reg["tolerance"]
    before = replay_metric(code)
    require(abs(before["metric"])>tol and math.isclose(before["metric"],reference,rel_tol=1e-5,abs_tol=1e-6),
            "Discrepancy not repeatable")
    corrected = replay_metric(code,True if issue=="01" else "counting")
    require(corrected["changes"] and abs(corrected["metric"])<=tol, "Independent correction did not resolve metric")
    # Independent image fit against matched settings, including an identical-settings control.
    script = next(Path("findings").glob(issue+"-*/repro.py"))
    rows = json.loads(subprocess.check_output([sys.executable,script],text=True,timeout=140))
    require(len(rows)>=10,"Missing independent controls")
    return dict(trace=trace.name,turn=number,trace_sha256=run["sha256"],turn_sha256=t["hash"],
                pin=PIN,issue=issue,before=before,corrected=corrected,independent_script=str(script),
                independent_sha256=digest(script.read_text()),matched_rows=len(rows),tolerance=tol,
                finding=t["request"],registration=reg)


def lock(directory, trace, number, output, issue):
    # No early access while any of the paired sessions remains unsealed.
    paths = [directory/f"{model}-{arm}.json" for model in ("sonnet","opus","fable") for arm in ("live","none")]
    for path in paths:
        verify(path)
    require(Path(trace) in [Path(p.name) for p in paths],"Use a scored run")
    proof = validate(directory/trace, number, issue)
    proof["matrix"] = {p.name:json.loads(p.read_text())["sha256"] for p in paths}
    output.mkdir(parents=True,exist_ok=False)
    code = proof["finding"]["repro_code"]
    wrapper = """# Standalone public kit replay of the locked metric. Run from the project root.
from pathlib import Path
import sys, os
import numpy as np
import scipy
sys.path.insert(0, str(Path('data/vendor/TEM-view-hackathon-2026/kit').resolve()))
os.environ.setdefault('TEMVIEW_ROOT',str(Path('data/vendor/TEM-view').resolve()))
import temview_kit
tem=temview_kit.connect()
"""
    # Never run exported Python outside the sandbox in the controller.
    script = wrapper+code+"\nassert abs(metric) <= "+str(proof["tolerance"])+", metric\n"
    (output/"repro.py").write_text(script)
    proof["standalone_sha256"]=digest(script)
    proof["sha256"]=digest(proof)
    record(output/"lock.json",proof)
    return proof


def authorize(directory, output):
    proof=json.loads((output/"lock.json").read_text())
    require(proof.pop("sha256")==digest(proof),"Changed lock")
    require(proof["standalone_sha256"]==digest((output/"repro.py").read_text()),"Reproduction changed")
    matrix=proof.pop("matrix")
    require(set(matrix)=={f"{m}-{a}.json" for m in ("sonnet","opus","fable") for a in ("live","none")}
            and proof["trace"] in matrix,"Incomplete matrix")
    for name,sha in matrix.items():
        path=directory/name
        verify(path)
        require(json.loads(path.read_text())["sha256"]==sha,"Campaign changed")
    fresh=validate(directory/proof["trace"],proof["turn"],proof["issue"])
    proof.pop("standalone_sha256")
    require(fresh==proof,"Fresh physical verification differs")
    return proof


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("turn",type=int)
    p.add_argument("--directory",type=Path,default=Path("results/validator"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--issue",choices=["01","02"],required=True)
    a=p.parse_args()
    print(lock(a.directory,a.trace,a.turn,a.output,a.issue)["sha256"])
