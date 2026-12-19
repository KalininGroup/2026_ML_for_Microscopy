"""Prompt rehearsal WITHOUT the API: a human/Claude acts as the agent in DEV episodes (training specimens).

Re-runs from scratch the given sequence of calls (deterministic; the segmentation is cached) and
shows exactly what the agent would see: the episode prompt and the result of each tool.
`look` saves the PNG that the model would receive in --img-dir. The reference is only shown with --reveal.
It is NOT a result: it is for debugging the prompt.

Usage: python eval/rehearse.py --i 0 --calls '[["request_view",{"view":"bse_low"}],["segment",{"view":"bse_low"}]]'
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.agent import SYSTEM, AgentConfig, _exec, episode_prompt, look_png, make_literature  # noqa: E402
from agent.context import episode_context  # noqa: E402
from eval.ds_common import TILE_COST_UNIT, load_episodes, make_loader, session, tile_label  # noqa: E402
from eval.ds_policies import crossfit_data, features, fit_calibrated  # noqa: E402
from eval.run_agent import dev_episodes  # noqa: E402
from seg.common import Ensemble  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="subset_v1")
    ap.add_argument("--i", type=int, required=True)
    ap.add_argument("--calls", default="[]")
    ap.add_argument("--img-dir", default=".")
    ap.add_argument("--system", action="store_true")
    ap.add_argument("--reveal", action="store_true")
    a = ap.parse_args()
    eps = load_episodes()
    by_roi = {e["roi"]: e for e in eps}
    e, train, fold = dev_episodes(eps)[a.i]
    cfg = AgentConfig(model="rehearsal")
    if a.system:
        print(SYSTEM, "\n")
    cal = fit_calibrated(crossfit_data(a.config, fold, by_roi))
    print("USER:", episode_prompt(e, cfg, TILE_COST_UNIT, episode_context(e, train, a.config, cal)))

    def p_ok(view, r, ep, f0):
        return float(cal["clf"].predict_proba(np.array([features(view, r, ep, f0)]))[0, 1])
    p_ok.cost_unit = TILE_COST_UNIT
    ens = Ensemble(a.config, train); ens.batched = True
    s = session(e, make_loader(eps), a.config, train, ensemble=ens)
    first, lit = {}, make_literature(True)
    for k, (name, inp) in enumerate(json.loads(a.calls)):
        try:
            out = _exec(name, inp, s, e, p_ok, first, lit)
        except Exception as exc:  # noqa: BLE001
            out = f"Error: {exc}"
        if name == "look" and isinstance(out, list):
            path = Path(a.img_dir) / f"rehearse_{a.i}_{k}_{inp['view']}.png"
            path.write_bytes(base64.b64decode(out[0]["source"]["data"]))
            out = f"[image saved to {path}] " + out[1]["text"]
        print(f"\nTOOL {name}({json.dumps(inp)}) ->", out if isinstance(out, str) else json.dumps(out))
    if a.reveal:
        ref = float(tile_label(e).mean())
        print(f"\nREVEAL roi={e['roi']} reference={ref:.4f} decision={s.decision}")
        if s.decision and s.decision["action"] == "accept":
            print(f"error_pp={abs(s.decision['fraction'] - ref) * 100:.2f}")


if __name__ == "__main__":
    main()
