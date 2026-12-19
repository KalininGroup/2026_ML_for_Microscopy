"""Write submission.ipynb: the official starter with the three EDIT cells switched to the risk planner."""
import json, sys
from pathlib import Path
src = Path(__file__).resolve().parent.parent / "ext" / "atomfab" / "src" / "hackathon" / "starter.ipynb"
example = sys.argv[1] if len(sys.argv) > 1 else "hexagon"
episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 16
eval_seed = int(sys.argv[3]) if len(sys.argv) > 3 else 845319
tag = f"{example}_{episodes}_{eval_seed}"
nb = json.load(open(src))
def code(i): return "".join(nb["cells"][i]["source"])
def put(i, s): nb["cells"][i]["source"] = s; nb["cells"][i]["outputs"] = []

c = code(3)
c = c.replace("INCLUDE_PLANNER = False", "INCLUDE_PLANNER = True ")
c = c.replace('RUN_DIR = Path(mkdtemp(prefix="atomfab-study-"))',
              'RUN_DIR = Path.cwd() / "runs"; RUN_DIR.mkdir(exist_ok=True); RUN_DIR = Path(mkdtemp(prefix="atomfab-study-", dir=RUN_DIR))\n'
              'sys.path.insert(0, str(Path.cwd())); from risk_planner import RiskPlanner')
assert "RiskPlanner" in c and "INCLUDE_PLANNER = True" in c
c = c.replace("""    "periodic_trimer":""", """    "fenced_hexagon": (StructureDesign("Fenced hexagon", 5, 4, target=(22, 23, 37, 38, 39, 40), protected=(2, 3),
                                       sensitive=(21, 24, 53, 56, 20, 25, 52, 57)), RunSettings(4, 40, 70, "stochastic")),
    "periodic_trimer":""")
assert "fenced_hexagon" in c
put(3, c)
c = code(2).replace("EPISODES = 16 ", f"EPISODES = {episodes} ").replace("EVAL_SEED = 845319", f"EVAL_SEED = {eval_seed}")
assert f"EPISODES = {episodes}" in c and f"EVAL_SEED = {eval_seed}" in c
put(2, c)

c = code(5).replace('EXAMPLE = "trimer"', f'EXAMPLE = "{example}"').replace("USE_DESIGNER = True", "USE_DESIGNER = False")
assert f'"{example}"' in c and "USE_DESIGNER = False" in c
put(5, c)

c = code(12)
c = c.replace("""def train_agent(env, seed):
    return Agent.train(env, seed=seed, **LEARNING)""",
"""# Risk-aware expectimax planner over the published site_rates. Training only estimates how often the
# hybrid JAX MD check rejects a swap (by the number of Si neighbours); the policy itself is model-based.
def train_agent(env, seed):
    return RiskPlanner.train(env, seed=seed, steps=LEARNING["steps"])""")
assert "RiskPlanner.train" in c
put(12, c)

c = code(19)
c = c.replace('LOADERS = {"policy": (Agent, "agent.json"), "sparse": (Agent, "sparse-agent.json"),',
              'LOADERS = {"policy": (RiskPlanner, "agent.json"), "sparse": (RiskPlanner, "sparse-agent.json"),')
c = c.replace('''WEIGHT, LEARNING = config["weights"], config["learning"]
\'\'\'''', '''WEIGHT, LEARNING = config["weights"], config["learning"]
import sys
sys.path.insert(0, str(HERE))
from risk_planner import RiskPlanner
\'\'\'''')
c = c.replace('''    module = directory / "fabrication_policy.py"''', '''    import shutil
    shutil.copy(Path.cwd() / "risk_planner.py", directory / "risk_planner.py")
    module = directory / "fabrication_policy.py"''')
assert c.count("RiskPlanner") >= 3 and "shutil.copy" in c
put(19, c)
json.dump(nb, open(f"submission_{tag}.ipynb", "w"), indent=1)
print(f"submission_{tag}.ipynb")
