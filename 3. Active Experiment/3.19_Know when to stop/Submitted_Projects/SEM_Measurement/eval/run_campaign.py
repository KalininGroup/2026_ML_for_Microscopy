"""Full agent campaign with ONE command (key read from a file outside the repo: agent/keyfile.py).

  python eval/run_campaign.py                 # dev (Sonnet ×1) → test subset_v1 (Opus: full + 3 ablations, ×3)
  python eval/run_campaign.py --optional      # + full_v1 Opus full ×3 + subset_v1 Sonnet full ×3
  python eval/run_campaign.py --max-usd 80    # stops before a stage if the measured spend exceeds it

It is resumable: each stage skips episodes already written. After dev there is a PLUMBING gate
(not a performance gate, so as not to implicitly tune anything on dev): if >10 % of episodes end with
error/refusal or without `decide`, it stops. At the end it summarizes and plots.
None of this changes the pre-registration: λ=0.1, llm_subset, 3 repetitions, ablations.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.summarize_agent import PRICES  # noqa: E402

PY = sys.executable
SONNET, OPUS = "claude-sonnet-5-5", "claude-opus-5-5"


def stages(optional):
    st = [("dev", "subset_v1", SONNET, [], 1)]
    for abl in ([], ["--no-vision"], ["--no-literature"], ["--no-metadata"]):
        st.append(("test", "subset_v1", OPUS, abl, 3))
    if optional:
        st += [("test", "full_v1", OPUS, [], 3), ("test", "subset_v1", SONNET, [], 3)]
    return st


def spent():
    usd = 0.0
    for f in (ROOT / "results/agent").glob("*/*/*/rep*.jsonl"):
        model = f.parent.name.split("__")[0]
        if model not in PRICES:
            continue
        p = PRICES[model]
        for l in f.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            for u in json.loads(l).get("usage") or []:
                if u:
                    usd += ((u.get("input_tokens") or 0) * p[0] + (u.get("cache_creation_input_tokens") or 0) * p[1]
                            + (u.get("cache_read_input_tokens") or 0) * p[2] + (u.get("output_tokens") or 0) * p[3]) / 1e6
    return usd


def plumbing_ok(cfg, split, tag):
    recs = [json.loads(l) for f in (ROOT / "results/agent" / cfg / split / tag).glob("rep*.jsonl")
            for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = sum(1 for r in recs if r.get("error") or r["decision"]["rationale"].startswith("forced"))
    print(f"[gate] {tag}: {bad}/{len(recs)} episodes with error or without decide")
    return len(recs) > 0 and bad / len(recs) <= 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optional", action="store_true")
    ap.add_argument("--max-usd", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from agent.keyfile import key_available
    if not key_available():
        sys.exit("No API key found (see agent/keyfile.py).")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    subprocess.run([PY, str(ROOT / "eval/estimate_cost.py"), "--exact"], env=env, check=False)
    for split, cfg, model, abl, reps in stages(a.optional):
        s = spent()
        if s > a.max_usd:
            sys.exit(f"Measured spend {s:.2f} USD > --max-usd {a.max_usd}; stopping before {split}/{cfg}/{model} {abl}.")
        print(f"\n=== {split} · {cfg} · {model} · {' '.join(abl) or 'full'} · ×{reps}  (spent so far {s:.2f} USD)", flush=True)
        subprocess.run([PY, str(ROOT / "eval/run_agent.py"), "--config", cfg, "--split", split, "--model", model,
                        "--lam", "0.1", "--reps", str(reps), "--workers", str(a.workers), *abl], env=env, check=True)
        if split == "dev":
            tag = f"{model}__lam0.1__full"
            subprocess.run([PY, str(ROOT / "eval/summarize_agent.py"), "--config", cfg, "--split", "dev"], env=env, check=True)
            if not plumbing_ok(cfg, "dev", tag):
                sys.exit("The dev plumbing gate failed: check the traces before spending on test.")
    for cfg in ("subset_v1", "full_v1"):
        if (ROOT / "results/agent" / cfg / "test").exists():
            subprocess.run([PY, str(ROOT / "eval/summarize_agent.py"), "--config", cfg, "--split", "test"], env=env, check=True)
            subprocess.run([PY, str(ROOT / "eval/plot_agent.py"), "--config", cfg], env=env, check=True)
    print(f"\nDone. Total measured spend: {spent():.2f} USD")


if __name__ == "__main__":
    main()
