"""Cross-check every case against the upstream evaluator in its own coordinate units."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preflight import HERE, DATA, read_csv, digest, json, SEMGridEnv
from sem_fastgym.agent.evaluation import enumerate_starts

if not __debug__:
    raise RuntimeError("Enable assertions for the checks")
cases = HERE / "starts.csv"
record = json.loads((HERE / "preflight.json").read_text(encoding="utf-8"))
assert digest(cases.read_bytes()) == record["inventory"]["starts_sha256"]
steps = {m["volume_id"]: tuple(int(m[k]) for k in ("step_dz_dac", "step_dsx_dac", "step_dsy_dac"))
         for m in read_csv(DATA / "volumes.csv")}
gym = SEMGridEnv(dataset_root=DATA, grid_ids=list(steps), action_set="full13", max_steps=25)
try:
    expected = enumerate_starts(gym)
    labels = {}
    for v in steps:
        labels[v] = {tuple(int(r[k]) for k in ("dZ", "dSx", "dSy")): r["filename"]
                     for r in read_csv(DATA / v / "dataset_labels.csv")}
    actual = []
    for c in read_csv(cases):
        v = c["volume"]
        offset = tuple(int(c[k])*d for k,d in zip(("z","x","y"),steps[v]))
        assert labels[v][offset] == Path(gym.grids[v].path(*offset)).name
        actual.append((v, offset))
    assert len(set(actual)) == len(actual) == len(expected) == 25346
    assert set(actual) == set(expected)
    print("All 25,346 offsets and frame names match upstream across 40 volumes.")
finally:
    gym.close()

