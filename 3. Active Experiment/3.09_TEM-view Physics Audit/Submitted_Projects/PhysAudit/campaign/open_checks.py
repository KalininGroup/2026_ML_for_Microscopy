"""Reissue all six submissions and their matched analytical controls without a model."""
import json
from pathlib import Path

from mic3.validator.gate import read_submission, replay_metric
from mic3.validator.replay import require

ROOT=Path("results/validator")
rows=[]
for row in json.loads((ROOT/"scorecard.json").read_text()):
    run,t,registration=read_submission(ROOT/(row["run"]+".json"),row["turn"])
    require(run["sha256"]==row["sha256"],"Scoring a different trace")
    code=t["request"]["repro_code"]
    observed=replay_metric(code)
    control=replay_metric(code,"counting" if row["issue"]=="02" else True)
    tol=registration["tolerance"]
    require(abs(observed["metric"]-t["result"]["metric"])<1e-6 and abs(observed["metric"])>tol,
            "Measured discrepancy did not repeat")
    require(bool(control["changes"]) and (abs(control["metric"])<=tol)==row["metric_control_pass"],
            "Review the independent control")
    rows.append(dict(run=row["run"],observed=observed,control=control,tolerance=tol))
    print(row["run"],observed["metric"],control["metric"],tol,flush=True)
(ROOT/"locks"/"metric_checks.json").write_text(json.dumps(rows,indent=2)+"\n")
