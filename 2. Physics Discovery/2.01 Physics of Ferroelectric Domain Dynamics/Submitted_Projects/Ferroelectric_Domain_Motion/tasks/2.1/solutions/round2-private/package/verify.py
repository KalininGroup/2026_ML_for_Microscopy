"""Turn an immutable prediction stream into a local offline Hillclimb problem."""
import base64
import os
import json
from pathlib import Path
import shutil
import subprocess
import zlib

def verify(hc, folder, start, stop, method, pred, targets):
    p = hc/"problems"/"motion"
    key = p/"hidden"
    key.mkdir(exist_ok=True)
    (key/"target.bin").write_bytes(targets)
    (key/"range.json").write_text(json.dumps([start,stop]))
    shutil.copyfile(Path(__file__).with_name("score.py"),p/"score.py")
    (p/"problem.yaml").write_text("""problem_id: motion
metric: disagreement
higher_is_better: false
description: description.md
contract: contract.md
run: run.py
score: score.py
time_limit_s: 30
baseline: baseline.py
private: [hidden]
allow_internet_during_solution: false
""")
    (p/"description.md").write_text("Local one-acquisition phase disagreement.")
    (p/"contract.md").write_text("Provide output bytes, one 245 by 246 mask per cut, big-endian with two zero pad bits.")
    (p/"instances.py").write_text("# See contract.md")
    (p/"run.py").write_text("""import os,runpy
from pathlib import Path
Path('output.bin').write_bytes(runpy.run_path(os.environ.get('HILLCLIMB_SOLUTION','solution.py'))['output'])
""")
    dest = p/"baseline.py" if method=="copy" else folder/"stream.py"
    dest.write_text("import zlib,base64\noutput=zlib.decompress(base64.b64decode("+repr(base64.b64encode(zlib.compress(pred)))+"))\n")
    args = ["hillclimb","verify","motion"]
    if method!="copy":
        args += ["--solution",str(dest)]
    elif os.environ.get("REPEAT_CONTROL")=="3":
        args += ["--repeat","3"]
    with (folder/"hillclimb.log").open("w") as log:
        subprocess.run(args,cwd=hc,stdout=log,stderr=subprocess.STDOUT,check=True)

