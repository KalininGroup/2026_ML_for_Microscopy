"""Build skill_bench_kaggle.ipynb: a self-contained Kaggle notebook that clones the public twin + bench repos,
starts EDMORE's TEM twin headless, writes our 3.13 skills (embedded from ../skills at build time) and scores them.

    python make_notebook.py            # rebuild after changing a skill

On Kaggle: Settings -> Internet ON (needed to clone and pip install); CPU is enough. Results land in
/kaggle/working/results/ (bench output + per-seed JSON lines)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T313 = HERE.parent
EDMORE_SHA = "82263a15a1d7be477c970e7fa24680b154ec2aea"
MLM3_SHA = "c1c12eb5086ae453ee9450a3a35d39a59ad72b27"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


skills = {p.name: p.read_text() for p in sorted((T313 / "skills").glob("*.py"))}
dev_run = (T313 / "dev_run.py").read_text()

cells = [
    md("""
# MLM3 challenge 3.13: score the skill folder on the TEM twin (Kaggle)

Clones EDMORE (TEM twin + AutoScript client wheels) and MLM3_Challenges (the bench) at pinned commits, starts the
twin headless, writes the skills embedded below and runs the official bench. **Settings → Internet must be ON.**
Edit the config cell to choose seeds/tasks; run several copies of this notebook with different `FIRST_SEED`s to
score more seeds in parallel.
"""),
    code("""
# ---- config -------------------------------------------------------------------------------------------------
SEEDS = 3                 # seeds per task
FIRST_SEED = 100          # unseen seeds: the factory developed on 1-99
TASKS = []                # [] = all five; or e.g. ["raster_count", "eucentric_height"]
MODE = "bench"            # "bench": official mlm3.skills scorer;  "dev": dev_run.py JSON lines per seed (one task)
DEV_TASK, DEV_SEEDS = "raster_count", "41,42,43"
"""),
    code(f"""
import os, subprocess, sys, time, socket, pathlib
W = pathlib.Path("/kaggle/working") if pathlib.Path("/kaggle/working").exists() else pathlib.Path.cwd()
SRC = W / "src"; SRC.mkdir(exist_ok=True)
def sh(cmd, **kw):
    print("$", cmd, flush=True); subprocess.run(cmd, shell=True, check=True, **kw)
def clone(url, sha, dest):
    if (dest / ".git").exists(): return
    dest.mkdir(parents=True, exist_ok=True)
    sh(f"git init -q {{dest}} && git -C {{dest}} remote add origin {{url}} && "
       f"git -C {{dest}} fetch -q --depth 1 origin {{sha}} && git -C {{dest}} checkout -q FETCH_HEAD")
clone("https://github.com/ben-mengz/EDMORE.git", "{EDMORE_SHA}", SRC / "EDMORE")
clone("https://github.com/christophys/MLM3_Challenges.git", "{MLM3_SHA}", SRC / "MLM3_Challenges")
"""),
    code("""
TT = SRC / "EDMORE" / "vendor" / "talos-twin"
sh(f"{sys.executable} -m pip install -q {TT}/wheels/*.whl numpy scipy numba pyyaml h5py matplotlib pillow "
   "scikit-image websockets playwright opencv-python-headless")
sh(f"{sys.executable} -m playwright install --with-deps chromium > {W}/playwright_install.log 2>&1")
"""),
    code("SKILLS = " + json.dumps(skills, indent=0) + "\nDEV_RUN = " + json.dumps(dev_run) + """
SK = W / "skills"; SK.mkdir(exist_ok=True)
for name, text in SKILLS.items():
    (SK / name).write_text(text)
print("skills:", sorted(SKILLS))
"""),
    code("""
# tw.py (dev helper used by dev_run.py), pointed at the cloned bench
(W / "tw.py").write_text(f'''import sys, json, numpy as np
sys.path.insert(0, {str(SRC / "MLM3_Challenges")!r})
from mlm3 import skills as bench
from autoscript_tem_microscope_client.structures import StagePosition
def connect(port=7524):
    return bench.connect(port)
def metrics(m):
    return bench.metrics(m)
''')
(W / "dev_run.py").write_text(DEV_RUN)
env = dict(os.environ, TEM_TWIN_LEAN="1", EDMORE=str(SRC / "EDMORE"))
log = open(W / "temtwin.log", "w")
twin = subprocess.Popen([sys.executable, "-m", "tem_twin3", "--headless"], cwd=TT, env=env, stdout=log, stderr=subprocess.STDOUT)
t0 = time.time()
while time.time() - t0 < 300:
    try:
        socket.create_connection(("127.0.0.1", 7524), timeout=1).close(); break
    except OSError:
        if twin.poll() is not None: raise RuntimeError(open(W / "temtwin.log").read()[-3000:])
        time.sleep(2)
else:
    raise RuntimeError("twin did not open port 7524")
# the port opens before the headless twin page connects: wait until a twin call answers
sys.path.insert(0, str(SRC / "MLM3_Challenges"))
os.environ["EDMORE"] = str(SRC / "EDMORE")
from mlm3 import skills as _bench
while True:
    try:
        _m = _bench.connect(7524); _bench._cfg(_m).get_value("twin.metrics"); break
    except Exception as ex:
        if time.time() - t0 > 600: raise RuntimeError("twin page never connected: %s" % ex)
        time.sleep(5)
print("twin up after %.0f s, pid %d" % (time.time() - t0, twin.pid))
"""),
    code("""
R = W / "results"; R.mkdir(exist_ok=True)
stamp = time.strftime("%Y%m%d-%H%M%S")
if MODE == "bench":
    cmd = [sys.executable, "-m", "mlm3.skills", str(SK), "--seeds", str(SEEDS), "--first-seed", str(FIRST_SEED)]
    if TASKS: cmd += ["--tasks", *TASKS]
    cwd, out = SRC / "MLM3_Challenges", R / f"bench_{stamp}_s{FIRST_SEED}.txt"
else:
    cmd = [sys.executable, "dev_run.py", DEV_TASK, DEV_SEEDS, str(SK / f"{DEV_TASK}.py")]
    cwd, out = W, R / f"dev_{DEV_TASK}_{stamp}.jsonl"
t0 = time.time()
with open(out, "w") as f:
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "Warn" in line: continue
        print(line, end=""); f.write(line); f.flush()
print("exit", p.wait(), "in %.0f s ->" % (time.time() - t0), out)
"""),
    code("""
twin.terminate(); twin.wait(30); print("twin stopped")
import shutil; shutil.rmtree(SRC, ignore_errors=True)   # keep the notebook output small (results/ only)
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "skill_bench_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out.relative_to(T313.parent), "with skills", sorted(skills))
