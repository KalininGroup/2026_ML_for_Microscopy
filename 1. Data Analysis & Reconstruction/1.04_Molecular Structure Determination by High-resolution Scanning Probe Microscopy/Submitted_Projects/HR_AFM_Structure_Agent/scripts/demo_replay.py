"""Replay one finished case step by step, for a live demo. Offline: reads the saved trace and predictions.

  python scripts/demo_replay.py                     # default: H2Pc-95 (correct, with evidence labels)
  python scripts/demo_replay.py --case TOAT_exp-187 # any case of the run
  python scripts/demo_replay.py --estimate          # + cost estimate for one meteorite target (dry run:
                                                    #   token count only, no paid call, nothing scored)
Steps: Claude's cores + evidence labels -> candidate pool -> top-3 ranked -> figure (experiment |
simulation | difference) -> final answer with confidence. --fast: no pauses, --no-open: don't open the figure.
"""
from __future__ import annotations

import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

RUN = ROOT / "results/eval/night_A2_test"
CASES = ROOT / "results/eval/night_A2_cases.csv"
TARGETS = ROOT / "references/meteorite_targets.csv"
FIG_DIR = ROOT / "results/final/demo"
T_RANK = 0.02                    # rank.rank softmax temperature


class Show:
    def __init__(self, pause: float):
        self.pause, self.n = pause, 0

    def step(self, title: str):
        self.n += 1
        time.sleep(self.pause)
        print(f"\n\033[1m[{self.n}] {title}\033[0m")

    def line(self, text: str = ""):
        print("    " + text)
        time.sleep(self.pause / 4)


def short(smi: str, n: int = 70) -> str:
    return smi if len(smi) <= n else smi[:n - 3] + "..."


def formula(smi: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m else "?"


def load_case(case_id: str) -> tuple[dict, dict, dict, Path]:
    preds = {json.loads(l)["case_id"]: json.loads(l) for l in (RUN / "predictions.jsonl").read_text().splitlines() if l}
    if case_id not in preds:
        raise SystemExit(f"{case_id} not in {RUN.name}; cases: {', '.join(sorted(preds))}")
    case = {r["case_id"]: r for r in csv.DictReader(open(CASES))}[case_id]
    score = {r["case_id"]: r for r in csv.DictReader(open(RUN / "per_case.csv"))}[case_id]
    trace = RUN / "runs" / Path(case["image"]).stem / "mol_0" / "trace.jsonl"
    return preds[case_id], case, score, trace


def tool_calls(trace: Path) -> list[dict]:
    calls = []
    if trace.exists():
        for line in trace.read_text().splitlines():
            d = json.loads(line)
            calls += [{"round": d["round"], **b} for b in d["content"] if b.get("type") == "tool_use"]
    return calls


def make_figure(pred: dict, case: dict, out: Path) -> Path:
    """experiment | simulation of the top candidate | difference (local ppafm, a few minutes, cached)."""
    from hrafm import simulate
    from hrafm.analysis import match_score, match_overlay
    from hrafm.rank import DEFAULT_HEIGHTS
    from final_report import _image, _dxmap
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img, dx, radii = _image(case, _dxmap())
    smi = pred["candidates"][0]["smiles"]
    sims = simulate.simulate_smiles(smi, FIG_DIR / "sims" / pred["case_id"], heights=DEFAULT_HEIGHTS)
    per = {h: match_score(img, s, dx, sim_filter=radii) for h, s in sims.items()}
    h = max(per, key=lambda k: per[k]["score"])
    o = match_overlay(img, sims[h], dx, per[h]["angle"], per[h]["mirror"], sim_filter=radii)
    v = np.abs(o["diff"]).max()
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.4))
    for a, im, t, kw in ((ax[0], o["exp"], f"experiment {pred['case_id']}", {"cmap": "gray"}),
                         (ax[1], o["sim"], f"simulation, top candidate\nz = {h} Å, NCC {per[h]['score']:.3f}", {"cmap": "gray"}),
                         (ax[2], o["diff"], "experiment − simulation", {"cmap": "RdBu_r", "vmin": -v, "vmax": v})):
        a.imshow(im, **kw); a.set_title(t, fontsize=9); a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=150); plt.close(fig)
    return out


def estimate_meteorite(show: Show, target: dict) -> dict:
    """Dry run of the agent on one meteorite target: counts tokens (free endpoint), reports the worst-case
    cost of the first call; raises before any paid call. Nothing is written to predictions."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from anthropic import Anthropic
    from hrafm.agent import run_frame
    from hrafm.cost_guard import Guard
    guard = Guard(Anthropic(), dry_run=True)
    run_frame(ROOT / target["png_path"], FIG_DIR / "dry_run", 1, guard=guard, dx=float(target["dx_A_per_px"]),
              generator=True, planar_only=False)
    est = guard.last_estimate or {}
    show.line(f"model {est.get('model')}, input {est.get('input_tokens')} tokens "
              f"(cacheable {est.get('cacheable')}), max output {est.get('max_tokens')}")
    show.line(f"worst case for the first call: ${est.get('next_call_worst', float('nan')):.4f}; per-molecule cap $0.10 "
              "(the test split averaged $0.033 per molecule)")
    return est


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="H2Pc-95")
    ap.add_argument("--pause", type=float, default=1.5)
    ap.add_argument("--fast", action="store_true", help="no pauses")
    ap.add_argument("--no-open", action="store_true", help="don't open the figure")
    ap.add_argument("--no-figure", action="store_true", help="skip the figure step (no simulation)")
    ap.add_argument("--estimate", action="store_true", help="run the meteorite dry run (token count only)")
    a = ap.parse_args(argv)
    show = Show(0 if a.fast else a.pause)
    pred, case, score, trace = load_case(a.case)
    calls = tool_calls(trace)

    print(f"\033[1mHR-AFM structure agent: replay of {a.case}\033[0m  ({Path(case['image']).name})")
    show.step("Claude looks at the image and proposes carbon cores")
    gen = [c for c in calls if c["name"] == "expand_and_rank"]
    for c in gen:
        inp = c["input"]
        for core in inp.get("cores", []):
            show.line(f"core: {short(core)}  ({formula(core)})")
        show.line(f"edge protrusions: {inp.get('edge_count')}, plausible groups: {inp.get('edge_groups')}")
    if not gen:
        show.line("(no expand_and_rank call in this trace)")
    ev = pred.get("evidence")
    if ev:
        show.line(f"evidence labels: core {ev.get('core')}, heteroatoms {ev.get('heteroatoms', '-')}")
        for sg in ev.get("side_groups", []):
            show.line(f"  side group at {sg.get('site')}: {sg.get('status')} {sg.get('options')} (basis: {sg.get('basis')})")
    show.line(f"tunnelling-current map used: {pred.get('used_current')}")

    show.step("RDKit expands the cores into a candidate pool")
    pool = pred.get("pool") or []
    show.line(f"{len(pool)} candidates in the saved record (the record keeps at most 30)" if pool else "no pool saved")
    for d in pool[:3]:
        show.line(f"{short(d['smiles'], 60):60s} source {str(d.get('source')).split(':')[0]}, extent {d.get('extent_A')} Å")
    for c in calls:
        if c["name"] == "rank_candidates":
            show.line(f"round {c['round']}: Claude asks to re-rank {len(c['input'].get('smiles_list', []))} candidates")
        if c["name"] == "simulate_and_compare":
            show.line(f"round {c['round']}: Claude simulates one more candidate itself")

    show.step("ppafm simulates each candidate at 3 tip heights and compares with the experiment")
    cands = pred["candidates"]
    p1 = max(cands[0]["p"], 1e-300)
    for i, c in enumerate(cands[:3], 1):
        gap = T_RANK * np.log(max(c["p"], 1e-300) / p1)
        show.line(f"{i}. p = {c['p']:.3f}  score gap to #1 = {gap:+.3f}  {formula(c['smiles']):10s} {short(c['smiles'], 55)}")

    show.step("Experiment | simulation | difference")
    fig = FIG_DIR / f"fig_{a.case}.png"
    if a.no_figure:
        show.line("(skipped)")
    else:
        if not fig.exists():
            show.line("simulating the top candidate (local ppafm, a few minutes, cached afterwards) ...")
            make_figure(pred, case, fig)
        show.line(str(fig.relative_to(ROOT)))
        if not a.no_open and sys.platform == "darwin":
            subprocess.run(["open", str(fig)], check=False)

    show.step("Final answer")
    top = cands[0]
    show.line(f"structure: {short(top['smiles'])}  ({formula(top['smiles'])})")
    conf = pred.get("confidence") or {}
    show.line(f"physics confidence p = {top['p']:.2f}; Claude's own confidence: "
              + (", ".join(f"{k} {v}" for k, v in conf.items()) if conf else "not given"))
    show.line(f"abstained: {pred.get('abstain', False)}; cost ${pred.get('cost_usd', 0):.3f}, {pred.get('seconds', 0) / 60:.1f} min")
    ok = score.get("correct") == "True"
    show.line(f"scored against the reference ({score['kind']}): {'CORRECT' if ok else 'WRONG'}, "
              f"core Tanimoto {score.get('core_tanimoto')}")
    show.line("note: stated confidence is overconfident overall (test ECE 0.60); see results/final/results.md")

    show.step("Live: cost estimate for one meteorite target (dry run, no paid call)")
    target = next(csv.DictReader(open(TARGETS)))
    cmd = f"python scripts/demo_replay.py --fast --no-figure --estimate   # {target['folder']}/{target['png']}"
    show.line(cmd)
    if a.estimate:
        estimate_meteorite(show, target)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
