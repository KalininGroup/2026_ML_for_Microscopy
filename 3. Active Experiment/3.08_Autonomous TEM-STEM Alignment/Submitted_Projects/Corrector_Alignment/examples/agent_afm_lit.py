# does reading the literature first make the agent a better operator?
# same AFM feedback-tuning task with and without Valency, scored on instrument measurements used
# and on the trace/retrace mismatch at the gain the agent commits to.
#   uv run python examples/agent_afm_lit.py lit
#   uv run python examples/agent_afm_lit.py nolit
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mickit.scope import AFM
from mickit.agent import run_agent, afm_tools

mode = sys.argv[1] if len(sys.argv) > 1 else "lit"
afm = AFM()
lines = [-1.5e-6, 0.0, 1.5e-6]


def mismatch_nm(I):
    e = []
    for c in lines:
        f = afm.line(c, I=I, trace="forward")[0].ravel()
        b = afm.line(c, I=I, trace="backward")[0].ravel()
        e.append(np.mean(np.abs(f - b)))
    return np.mean(e) * 1e9


answer = {}


def commit_gain(I, reasoning):
    answer.update(I=I, reasoning=reasoning)
    return f"committed I={I}", []


tools = afm_tools(afm) + [{
    "name": "commit_gain", "fn": commit_gain,
    "description": "Commit the final integral gain. Call once, at the end.",
    "input_schema": {"type": "object", "properties": {
        "I": {"type": "number"}, "reasoning": {"type": "string"}}, "required": ["I", "reasoning"]}}]

system = ("You are operating an atomic force microscope (a digital twin) in tapping mode. Every instrument "
          "measurement (trace_retrace, scan_image, spectrum_at) costs tip wear and time, so use as few as you can.")
task = ("The feedback integral gain I is untuned. Find the I that makes trace and retrace agree best, "
        "then call commit_gain. Report how many instrument measurements you used.")

if mode == "lit":
    from mickit import valency
    tools += valency.tools()
    system += (" You can search the scientific literature with the Valency tools. Before measuring, look up "
               "how integral gain affects height tracking in AFM feedback and how experts tune it, and use "
               "what you find to pick where to measure. When a choice comes from a paper, cite it by title "
               "and ID in your reasoning.")

msgs, R = run_agent(task, tools, system=system, max_steps=30, name=f"afm-{mode}")

log = [json.loads(l) for l in open(os.path.join(R.dir, "log.jsonl"))]
used = sum(1 for l in log if l.get("tool") in ("trace_retrace", "scan_image", "spectrum_at"))
lit = sum(1 for l in log if l.get("tool", "").startswith(("semantic", "search", "get_", "find_", "export")))
score = {"mode": mode, "instrument_measurements": used, "literature_calls": lit}
if "I" in answer:
    score.update(I=answer["I"], mismatch_nm=round(float(mismatch_nm(answer["I"])), 3))
if mode == "lit":
    score["valency_calls_billed"] = valency.calls_made
print(score)
json.dump({**score, "reasoning": answer.get("reasoning")}, open(os.path.join(R.dir, "score.json"), "w"), indent=1)
