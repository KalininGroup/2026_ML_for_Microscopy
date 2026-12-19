"""Build a Hillclimb verifier over cached coordinates. Local, offline, no search."""

import os
import subprocess
import sys
from pathlib import Path


def init(root, folder, baseline):
    root.mkdir(exist_ok=True, parents=True)
    problem = root / "problems/metrology"
    if not problem.exists():
        subprocess.run(["hillclimb", "init"], cwd=root, check=True)
        subprocess.run(
            ["hillclimb", "problem", "new", "metrology"], cwd=root, check=True
        )
    (problem / "description.md").write_text(
        "Minimize projected pair MAE including 100 pm per lost pair and extra column."
    )
    (problem / "contract.md").write_text(
        "Output all predicted x,y pixel coordinates in CSV using original string IDs."
    )
    (problem / "problem.yaml").write_text("""problem_id: metrology
metric: penalized-mae-pm
higher_is_better: false
description: description.md
contract: contract.md
run: run.py
score: score.py
time_limit_s: 120
baseline: baseline.py
allow_internet_during_solution: false
""")
    (problem / "instances.py").write_text(f"folder={str(folder.resolve())!r}\n")
    (problem / "baseline.py").write_text(f"csv_path={str(baseline.resolve())!r}\n")
    (problem / "run.py").write_text("""import os,runpy,shutil
p=runpy.run_path(os.environ.get('HILLCLIMB_SOLUTION','solution.py'))
shutil.copyfile(p["csv_path"],"output.json")
""")
    (problem / "score.py").write_text(f"""import os
from instances import folder
py={sys.executable!r}
os.execv(py,[py,'-B',{str(Path(__file__).resolve())!r},'score',folder])
""")


def score(folder):
    import json

    from exchange import inputs, rows
    from score import evaluate

    table = evaluate(folder, inputs(folder), dict(method="output.json"), Path("result"))
    cases = {
        r["image_id"]: float(r["penalty_sum"]) / int(r["pairs"])
        for r in rows("result/frames.csv")
    }
    Path(os.environ["HILLCLIMB_RESULT"]).write_text(
        json.dumps(dict(score=table[0][-1], instances=cases))
    )


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(Path(sys.argv[2]))
    else:
        init(*map(Path, sys.argv[1:]))
