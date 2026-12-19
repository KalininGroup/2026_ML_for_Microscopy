# DEV ONLY: uses ground truth for development, never used by the agent
# Development script; excluded from the agent execution path.
"""DEV: replay saved agent measurements (AGENT_DUMP_DIR json) through an estimator at several budgets, offline.
Scores with oracle.truth_q (score.py's formula). Splits fit S1..S22 / held-out S23..S33.

usage: python replay.py <dump_dir> [key=value estimator params ...]
"""
import json, pathlib, re, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from prior import prior_params
from estimate2 import estimate2_quantiles
from estimate import mixture_quantiles
from oracle import truth_q, Q

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUDGETS = (0, 30, 60, 120, 300)


def load(dump_dir, folder="train"):
    by_line = {}
    for f in pathlib.Path(dump_dir).glob("meas_*.json"):
        j = json.loads(f.read_text()); by_line[j["line1"]] = j
    rows = []
    for f in sorted((ROOT / f"tem_cnt_data/{folder}").glob("*.toml"), key=lambda f: int(f.stem[1:])):
        text = f.read_text(); line1 = text.splitlines()[0]
        if line1 in by_line:
            rows.append((f.stem, line1, truth_q(text), by_line[line1]))
    return rows


def score(rows, **kw):
    out = {}
    for stem, line1, tq, j in rows:
        mix = prior_params(line1)["mixture"]
        cat = float(re.search(r"catalyst_nm = ([\d.]+)", line1).group(1))
        d, t = np.array(j["d"]), np.array(j["t"])
        out[stem] = [np.abs(np.quantile(estimate2_quantiles(d[t <= b], mix, cat, **kw), Q) - tq).mean() for b in BUDGETS]
    return out


def report(out, label=""):
    fit = [v for k, v in out.items() if int(k[1:]) <= 22]; ho = [v for k, v in out.items() if int(k[1:]) > 22]
    f = np.mean(fit, 0); h = np.mean(ho, 0); a = np.mean(list(out.values()), 0)
    fmt = lambda x: " ".join(f"{b}s:{v:.3f}" for b, v in zip(BUDGETS, x))
    print(f"{label:30s} fit[{len(fit)}] {fmt(f)} | held-out[{len(ho)}] {fmt(h)} | all {fmt(a)}")
    return f, h


if __name__ == "__main__":
    rows = load(sys.argv[1])
    kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])}
    report(score(rows, **kw), str(kw))
