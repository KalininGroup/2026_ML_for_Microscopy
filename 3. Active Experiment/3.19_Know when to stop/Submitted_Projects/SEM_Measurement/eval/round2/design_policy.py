"""Round 2 · Claude (via the API, clean session) DESIGNS the stopping policy as Python code.

Pre-registered in eval/PREREG_domain_shift.md §8. For each fold (held-out specimen F):
- The designer receives only data from the TWO training specimens: cross-fit predictions
  (model from one specimen → episodes of the other, all conditions) with their reference fraction.
  Nothing from the held-out: this is asserted.
- Tools: analyze(code) (explore the data), evaluate_policy(code) (cross-validation between the
  two training specimens, with always_low/always_high as reference) and submit_policy(...).
- `lit` arm: the prompt includes the Valency literature notes frozen before round 1
  (agent/literature_cache.json, sha256 in §7) and the designer declares which notes it used in each rule.
  `nolit` arm: the same prompt without the notes.
- 3 independent designs per arm and fold (rep 0-2). Nothing from round 1 (test results) enters
  the prompt: the text is frozen by hash in §8.

Usage: python eval/round2/design_policy.py --arm lit --rep 0 [--fold AsCast] [--model claude-opus-5-5]
Output: results/round2/designs/<arm>/rep<k>/<fold>/{policy.py, submission.json, transcript.json, usage.json}
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.ds_common import TILE_COST_UNIT, load_episodes, tile_label  # noqa: E402
from eval.ds_policies import crossfit_data  # noqa: E402
from seg.common import ROOT, SPECIMENS  # noqa: E402

OUT = ROOT / "results/round2/designs"
RUNNER = Path(__file__).with_name("sandbox_runner.py")
LIT_CACHE = ROOT / "agent/literature_cache.json"
MAX_TURNS = 20
MAX_ANALYZE = 8
MAX_EVALUATE = 6
CONFIG = "subset_v1"

SYSTEM = """You are designing an automatic acquisition-and-stopping policy for a scanning electron \
microscope (SEM). The policy will be deployed without any human or LLM in the loop, so you must deliver \
it as deterministic Python code.

## Task the policy solves
Each episode is one 512x512 tile of a registered region of high-chromium white cast iron, imaged at one \
instrument condition (microscope model and accelerating voltage). The goal is the area fraction of \
eutectic carbides in the tile. A fixed segmentation model (an ensemble of U-Nets) converts any acquired \
view into a carbide fraction plus uncertainty signals. The segmentation model was trained ONLY on \
Helios NanoLab images at 10 kV (BSE and SE detectors); at other microscopes and voltages it may be \
unreliable, sometimes while still looking confident.

Views: up to six registered acquisitions of the same tile: detector in {bse, se, inlens} x dwell in \
{low, high}. Not every episode has every view. Every episode starts with `bse_low` already acquired and \
paid for. The policy may acquire further views (each one is paid for), then must either ACCEPT a carbide \
fraction or ABSTAIN.

Utility per episode (this is what is scored):
  +1 if it accepts a fraction within 5 percentage points of the reference fraction,
  -2 if it accepts a fraction that is off by more than 5 pp (a "wrong stop"),
   0 if it abstains,
  minus lambda * (total acquisition cost in units of C), with lambda = 0.1.
Cost of a view = dwell time x pixels; C = one 10 us dwell view of the tile. `cost_units` already gives \
each view's cost in C; bse_low's cost is always charged.

## Deployment (how your code will be used)
There are three specimens (heat-treatment states). For a held-out specimen, your `fit` is called once on \
all the training episodes you are given now (two specimens), and then `act` is called on episodes of \
the third, never-seen specimen. At deployment the segmentation comes from an ensemble trained on both \
training specimens (in the training data you see, each episode was segmented by a model trained on the \
other training specimen only), so the deployment segmentations are similar but not identical in quality.

## Data you receive (training specimens only)
`episodes` is a list of dicts:
  specimen_state, region, tile, sem (microscope), kv (volts), etching, kind,
  condition_seen_by_segmenter (True only for Helios NanoLab at 10 kV), lam (0.1),
  reference_fraction (ground truth, training data only),
  views: {view_name: {cost_units, fraction, fraction_std, fraction_soft, uncertain_px}}
where fraction = predicted carbide fraction (0-1), fraction_std = std of the fraction across ensemble \
members, fraction_soft = mean probability, uncertain_px = fraction of pixels with probability in an \
uncertain band.

## Required code interface
Define exactly these two functions (Python 3.11, standard library and numpy only, no file or network I/O):

def fit(train_episodes):
    # train_episodes: list of episode dicts as above (with reference_fraction and segmentations).
    # Return any picklable state.

def act(state, episode, observe):
    # episode: dict with sem, kv, etching, kind, specimen_state, condition_seen_by_segmenter, lam,
    #          views: {view_name: {"cost_units": float}}  (no segmentations, no reference)
    # observe(view_name) -> {fraction, fraction_std, fraction_soft, uncertain_px}; the first call for
    #          a view acquires it and charges its cost; bse_low is already paid.
    # Return {"action": "accept", "fraction": float} or {"action": "abstain"}.

## Tools
- analyze(code): runs Python with the variable `episodes` defined; returns what it prints. Use it to \
explore the data. At most %(max_analyze)d calls.
- evaluate_policy(code): runs your fit/act in cross-validation between the two training specimens (fit \
on one, evaluate on the other, both directions) and returns macro utility, coverage, wrong-stop rate, \
cost, MAE, with always_low and always_high as references and a breakdown by microscope and voltage. \
At most %(max_evaluate)d calls.
- submit_policy(code, design_notes, literature_used): submits the final policy. Call it exactly once, \
before running out of turns (%(max_turns)d model turns in total).

## Guidance
- Only two training specimens are available, so cross-validation is noisy and cells (microscope x \
voltage x view) are small. Prefer policies that should generalize to a new specimen over ones that \
squeeze the last bit out of this data. Keep the policy readable: a reviewer must be able to audit it.
- In design_notes, state each rule of the policy and the evidence for it.
%(literature)s"""

LIT_SECTION = """
## Literature notes
The notes below were retrieved with the Valency literature search tool (paraphrased only from paper \
abstracts). Use them where they are relevant; they are not data from this instrument. In \
submit_policy, `literature_used` must list the keys of the notes that actually shaped a rule of your \
policy, and design_notes must say which rule each one shaped (an empty list is acceptable).

%s
"""

NOLIT_SECTION = """
`literature_used` in submit_policy must be an empty list (no literature notes are provided).
"""

TOOLS = [
    {"name": "analyze", "description": "Run Python code with `episodes` (training data) defined; returns stdout.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"],
                      "additionalProperties": False}},
    {"name": "evaluate_policy", "description": "Cross-validate a policy (code defining fit and act) between the "
                                               "two training specimens; returns metrics and references.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"],
                      "additionalProperties": False}},
    {"name": "submit_policy", "description": "Submit the final policy. Call once.",
     "input_schema": {"type": "object", "properties": {
         "code": {"type": "string"}, "design_notes": {"type": "string"},
         "literature_used": {"type": "array", "items": {"type": "string"}}},
         "required": ["code", "design_notes", "literature_used"], "additionalProperties": False}},
]


def literature_block():
    cache = json.loads(LIT_CACHE.read_text(encoding="utf-8"))
    notes = {k: v for k, v in cache.items() if not k.startswith("_")}
    return "\n".join(f"- [{k}] {v['nota']} (source: {v['cita'] or 'none'})" for k, v in notes.items())


def system_prompt(arm):
    lit = LIT_SECTION % literature_block() if arm == "lit" else NOLIT_SECTION
    return SYSTEM % {"max_analyze": MAX_ANALYZE, "max_evaluate": MAX_EVALUATE, "max_turns": MAX_TURNS,
                     "literature": lit}


def fold_data(held):
    """Cross-fit episodes of the fold: only training specimens, with their reference (allowed)."""
    eps = load_episodes(False)
    by_roi = {e["roi"]: e for e in eps}
    tables = crossfit_data(CONFIG, held, by_roi)
    out = []
    for ep, rows, ref in tables:
        assert ep["specimen"] != held
        out.append({
            "specimen_state": ep["specimen"], "region": ep["region"], "tile": ep["tile"], "sem": ep["sem"],
            "kv": ep["kv"], "etching": ep["etching"], "kind": ep["kind"],
            "condition_seen_by_segmenter": ep["sem"] == "Helios NanoLab" and ep["kv"] == 10000, "lam": 0.1,
            "reference_fraction": round(ref, 5),
            "views": {v: {"cost_units": round(ep["views"][v]["dwell_s"] * 1e6 * 512 * 512 / TILE_COST_UNIT, 4),
                          **{k: round(float(r[k]), 5) for k in ("fraction", "fraction_std", "fraction_soft",
                                                                 "uncertain_px")}}
                      for v, r in rows.items()}})
    assert held not in {e["specimen_state"] for e in out}
    return out


def sandbox(mode, code, data_path, timeout=300):
    with tempfile.TemporaryDirectory() as td:
        cp, op = Path(td) / "code.py", Path(td) / "out.json"
        cp.write_text(code, encoding="utf-8")
        try:
            subprocess.run([sys.executable, "-I", str(RUNNER), mode, str(cp), str(data_path), str(op)],
                           timeout=timeout, check=False, capture_output=True, cwd=td)
        except subprocess.TimeoutExpired:
            return {"error": f"timeout after {timeout}s"}
        if not op.exists():
            return {"error": "runner produced no output"}
        return json.loads(op.read_text(encoding="utf-8"))


def design(arm, rep, held, model, effort):
    from agent.agent import AnthropicClient
    out = OUT / arm / f"rep{rep}" / held
    if (out / "submission.json").exists():
        print(f"ya existe {out}, se omite", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    data = fold_data(held)
    data_path = out / "train_data.json"
    data_path.write_text(json.dumps(data), encoding="utf-8")
    client = AnthropicClient()
    system = system_prompt(arm)
    first = (f"Training data: {len(data)} episodes from the training specimens "
             f"{sorted({e['specimen_state'] for e in data})}. Design the policy.")
    messages = [{"role": "user", "content": first}]
    usage, served, counts, submission, last_eval_code = [], [], {"analyze": 0, "evaluate_policy": 0}, None, None
    for turn in range(MAX_TURNS):
        left = MAX_TURNS - turn
        kw = dict(model=model, max_tokens=16000, system=system, tools=TOOLS, messages=messages,
                  thinking={"type": "adaptive"}, output_config={"effort": effort},
                  cache_control={"type": "ephemeral"})
        resp = client.create(**kw)
        usage.append(resp.usage.model_dump())
        served.append(resp.model)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "pause_turn":
            continue
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": f"Use the tools; submit_policy is required ({left - 1} turns left)."})
            continue
        results = []
        for b in uses:
            if b.name == "submit_policy":
                submission = dict(b.input)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Submitted."})
                continue
            key = b.name
            lim = MAX_ANALYZE if key == "analyze" else MAX_EVALUATE
            if counts[key] >= lim:
                results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                "content": f"Limit of {lim} {key} calls reached."})
                continue
            counts[key] += 1
            r = sandbox("analyze" if key == "analyze" else "evaluate", b.input["code"], data_path)
            if key == "evaluate_policy":
                last_eval_code = b.input["code"]
            txt = json.dumps(r, indent=1)
            if len(txt) > 12000:
                txt = txt[:12000] + "\n...[truncated]"
            results.append({"type": "tool_result", "tool_use_id": b.id,
                            "content": txt + f"\n[{key} calls used: {counts[key]}/{lim}; model turns left: {left - 1}]"})
        messages.append({"role": "user", "content": results})
        if submission is not None:
            break
    forced = submission is None
    if forced:  # pre-registered: if it does not submit, the last evaluated code is used; if none, always abstain
        submission = {"code": last_eval_code or "def fit(t):\n    return None\n\ndef act(s, e, o):\n    return {'action': 'abstain'}\n",
                      "design_notes": "FORCED: no submit_policy within the turn limit", "literature_used": []}
    check = sandbox("evaluate", submission["code"], data_path)
    (out / "policy.py").write_text(submission["code"], encoding="utf-8")
    (out / "submission.json").write_text(json.dumps({
        "arm": arm, "rep": rep, "held_out": held, "model": model, "effort": effort, "forced": forced,
        "served_models": served, "tool_counts": counts, "design_notes": submission["design_notes"],
        "literature_used": submission["literature_used"], "crossval_of_submitted": check.get("evaluation"),
        "crossval_error": check.get("error")}, indent=1, default=str), encoding="utf-8")
    (out / "usage.json").write_text(json.dumps(usage, indent=1), encoding="utf-8")
    from agent.agent import _serializable
    (out / "transcript.json").write_text(json.dumps({"system": system, "messages": _serializable(messages)},
                                                    indent=1, default=str), encoding="utf-8")
    data_path.unlink()  # regenerated with fold_data(); not versioned
    m = (check.get("evaluation") or {}).get("macro", {}).get("policy", {})
    print(f"[{arm} rep{rep} {held}] forced={forced} tools={counts} cv_U@0.1={m.get('utility@0.1')} "
          f"lit={submission['literature_used']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["lit", "nolit"], required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--fold", choices=SPECIMENS)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args()
    for held in ([a.fold] if a.fold else SPECIMENS):
        t0 = time.time()
        design(a.arm, a.rep, held, a.model, a.effort)
        print(f"  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
