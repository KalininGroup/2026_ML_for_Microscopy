"""Claude agent that diagnoses one TEM series at a time with the physics tools (manual tool-use loop).

    python agent/run_agent.py --split dev --model claude-sonnet-5-5 --repeat 0
    python agent/run_agent.py --split dev --model claude-opus-5-5 --repeat 0 --ablate vision
    python agent/run_agent.py --cases case-001 case-003 --model claude-sonnet-5-5

The API key is read at runtime from D:/Proyectos/anthropic_key.txt (outside the repo) and passed explicitly; it is
never printed or logged. Full JSON traces go to results/agent_traces/<run>/<case>.json; a summary CSV with label,
confidence, onset, kind, tokens and cost per case goes next to them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "src"))
import tools as T  # noqa: E402
from sib.io import load_cases  # noqa: E402

KEY_FILE = Path("D:/Proyectos/anthropic_key.txt")
PRICES = {"claude-sonnet-5-5": (2.0, 10.0, 0.10), "claude-opus-5-5": (4.0, 20.0, 0.20)}  # $/MTok in, out, cache read

SYSTEM = (ROOT / "agent" / "prompts" / "v0.txt").read_text(encoding="utf8")

VERDICT = {"name": "submit_verdict", "description": "Submit the final diagnosis for this case (call exactly once).",
           "strict": True,
           "input_schema": {"type": "object", "additionalProperties": False,
                            "required": ["label", "confidence", "onset_frame", "artifact_kind", "rationale"],
                            "properties": {
                                "label": {"type": "string", "enum": ["sample", "instrument", "beam"]},
                                "confidence": {"type": "number"},
                                "onset_frame": {"type": "integer", "description": "first frame that shows the change (1-4), or -1 for sample"},
                                "artifact_kind": {"type": "string", "enum": ["none", "focus step", "astigmatism step", "unlogged drift",
                                                                              "detector defect", "radiolysis", "knock-on", "unknown"]},
                                "rationale": {"type": "string", "description": "2-4 sentences citing the measurements that decided it"}}}}


def client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=KEY_FILE.read_text().strip(), max_retries=4)


def tool_specs(ablate: set) -> list:
    specs = [s for s in T.TOOL_SPECS if not ({"look"} & ablate and s["name"] == "look")
             and not ("priors" in ablate and s["name"] == "physics_prior")
             and not ("literature" in ablate and s["name"] == "literature")]
    return specs + [VERDICT]


def run_case(cl, case: str, model: str, ablate: set, effort: str, system: str = None, max_turns: int = 12,
             sim: bool = False) -> dict:
    system = system or SYSTEM
    specs = tool_specs(ablate)
    if sim:  # P4b: digital-twin experiments (agent/simulate_tool.py)
        import simulate_tool as ST
        specs = specs[:-1] + [ST.SIM_SPEC] + specs[-1:]  # keep submit_verdict last
        max_turns = max(max_turns, 18)
    msgs = [{"role": "user", "content": f"Diagnose case {case}. Use the tools, then submit_verdict."}]
    trace, usage = [], {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    verdict, t0 = None, time.time()
    for turn in range(max_turns):
        # server-side refusal fallback (beta) so a classifier false positive does not lose the case
        resp = cl.beta.messages.create(model=model, max_tokens=16000, system=system, tools=specs, messages=msgs,
                                       thinking={"type": "adaptive"}, output_config={"effort": effort},
                                       cache_control={"type": "ephemeral"},
                                       betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        u = resp.usage
        usage["input"] += u.input_tokens
        usage["output"] += u.output_tokens
        usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        content = [b.model_dump(exclude_none=True) for b in resp.content]
        trace.append({"turn": turn, "stop_reason": resp.stop_reason, "content": content})
        msgs.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "refusal":
            break
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            msgs.append({"role": "user", "content": "Please call submit_verdict now."})
            continue
        results = []
        for b in uses:
            if b.name == "submit_verdict":
                verdict = dict(b.input)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": "recorded"})
                continue
            try:
                if b.name == "look":
                    meta, png = T.look(b.input["case"])
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": [
                        {"type": "text", "text": json.dumps(meta)},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}]})
                    trace.append({"tool": "look", "input": b.input, "output": meta})
                elif b.name == "simulate_hypothesis":
                    n_sim = sum(1 for x in trace if x.get("tool") == "simulate_hypothesis")
                    out = ST.simulate_hypothesis(**b.input) if n_sim < 4 else {"refused": "simulation budget (4) used"}
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out)})
                    trace.append({"tool": b.name, "input": b.input, "output": out})
                else:
                    out = T.TOOLS[b.name](**b.input)
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out)})
                    trace.append({"tool": b.name, "input": b.input, "output": out})
            except Exception as e:  # report to the model, keep going
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": f"error: {e!r}", "is_error": True})
        msgs.append({"role": "user", "content": results})
        if verdict is not None:
            break
    pin, pout, pcr = PRICES.get(model, (4.0, 20.0, 0.2))
    cost = (usage["input"] * pin + usage["cache_write"] * pin * 1.25 + usage["cache_read"] * pcr + usage["output"] * pout) / 1e6
    return {"case": case, "model": model, "ablate": sorted(ablate), "effort": effort, "verdict": verdict,
            "usage": usage, "cost_usd": round(cost, 4), "seconds": round(time.time() - t0, 1), "trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--ablate", nargs="*", default=[], help="look, priors, literature")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--prompt", default="v0")
    ap.add_argument("--sim", action="store_true", help="P4b: add the simulate_hypothesis tool")
    a = ap.parse_args()
    cases = a.cases or [c.case for c in load_cases() if c.split == a.split]
    ablate = set(a.ablate)
    system = (ROOT / "agent" / "prompts" / f"{a.prompt}.txt").read_text(encoding="utf8")
    run = f"{a.model}_{a.effort}_{a.prompt}_r{a.repeat}" + (f"_no-{'-'.join(sorted(ablate))}" if ablate else "") + ("_sim" if a.sim else "") + (f"_{a.tag}" if a.tag else "")
    out = ROOT / "results" / "agent_traces" / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a) | {"system_prompt": system}, indent=1))
    cl = client()
    todo = [c for c in cases if not (out / f"{c}.json").exists()]

    def one(c):
        r = run_case(cl, c, a.model, ablate, a.effort, system, sim=a.sim)
        (out / f"{c}.json").write_text(json.dumps(r, indent=1, default=str))
        v = r["verdict"] or {}
        print(f"{c} {v.get('label')} conf={v.get('confidence')} ${r['cost_usd']:.3f} {r['seconds']}s", flush=True)
        return r

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    rows = []
    for c in cases:
        r = json.loads((out / f"{c}.json").read_text())
        v = r["verdict"] or {}
        rows.append({"case": c, "label": v.get("label", ""), "confidence": v.get("confidence"), "onset_frame": v.get("onset_frame"),
                     "artifact_kind": v.get("artifact_kind"), "cost_usd": r["cost_usd"], **{f"tok_{k}": x for k, x in r["usage"].items()},
                     "n_tool_calls": sum(1 for t in r["trace"] if "tool" in t), "rationale": v.get("rationale", "")})
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    print(f"run {run}: {len(df)} cases, total ${df.cost_usd.sum():.2f}, mean tools {df.n_tool_calls.mean():.1f}")


if __name__ == "__main__":
    main()
