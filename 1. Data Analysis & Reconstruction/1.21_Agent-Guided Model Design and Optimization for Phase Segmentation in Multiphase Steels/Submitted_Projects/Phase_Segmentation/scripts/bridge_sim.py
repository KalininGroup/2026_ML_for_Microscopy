"""Run the real v2 harness with a file-bridge model, so a Claude Code subagent can play the LLM behind the API.

    python scripts/bridge_sim.py run  --sim SIM --bridge BR [--track B2]   # the harness (background)
    python scripts/bridge_sim.py next --bridge BR                          # the "model": wait for the next request

`next` blocks until the harness sends a request, prints it (system prompt only when it changed), and
says where to write the reply. It prints DONE when the track has ended. Training is the simulation
runner of scripts/agent_tools.py (synthetic data, CPU); literature is off.
"""

import argparse
import hashlib
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run(a):
    from agent_tools import runner_for
    from mh3.agent.bridge import BridgeChatModel
    from mh3.agent.loop_v2 import AgentLoopV2
    from mh3.agent.trace import Tracer

    from mh3.agent.models import make_model
    from mh3.literature import load_env_file
    load_env_file()

    def factory(name, role, meter):
        if role != "main" and a.critic == "api":  # a real API call (needs ANTHROPIC_API_KEY)
            return make_model(name, role, meter)  # the router's choice: B2 = the one model, B3 = per role
        # each role has its own folder, so a separate subagent can answer it independently
        return BridgeChatModel(bridge_dir=a.bridge if role == "main" else os.path.join(a.bridge, role), role=role, model_name=name, callbacks=[meter],
                               metadata={"mh3_role": role})
    tracer = Tracer(os.path.join(a.bridge, "trace.txt"))
    from mh3.literature import LiteratureSession, Settings
    lit = LiteratureSession(a.track, settings=Settings(calls_per_try=a.lit_calls)) if a.lit_calls else None
    loop = AgentLoopV2(a.track, lit=lit, max_gpu_c=a.max_gpu_c, runner=runner_for(a.sim), results_dir=a.sim, model_factory=factory, tracer=tracer,
                       summary_path=a.b0_summary or os.path.join(a.sim, "b0_summary.json"), tries=a.tries,
                       cooldown_s=a.cooldown)
    try:
        best = loop.run_track()
        print("best kept:", best and best["change"])
    finally:
        open(os.path.join(a.bridge, "DONE"), "w").close()


def next_request(a):
    seen_path = os.path.join(a.bridge, "seen.json")
    while True:
        reqs = sorted(f for f in os.listdir(a.bridge) if f.startswith("req-") and f.endswith(".json"))
        todo = [f for f in reqs if not os.path.exists(os.path.join(a.bridge, f.replace("req-", "res-")))]
        if todo:
            break
        if any(os.path.exists(os.path.join(d, "DONE")) for d in (a.bridge, os.path.dirname(a.bridge))):  # role folders
            print("DONE: the harness has ended. Stop.")
            return
        time.sleep(1)
    f = todo[0]
    req = json.load(open(os.path.join(a.bridge, f), encoding="utf-8"))
    seen = json.load(open(seen_path)) if os.path.exists(seen_path) else {}
    out = [f"=== REQUEST {req['n']} | you are the model '{req['model']}' in role '{req['role']}' ===",
           f"Reply by writing JSON to: {os.path.join(a.bridge, f.replace('req-', 'res-'))}",
           'Format: {"text": "...", "tool_calls": [{"name": "<tool>", "args": {...}}]}  (empty tool_calls = final answer)',
           "", "--- TOOLS ---"]
    tkey = req["role"] + ":tools"
    th = hashlib.sha1(json.dumps(req["tools"]).encode()).hexdigest()
    if seen.get(tkey) == th:
        out.append("(same tools as your previous request in this role: " + ", ".join(t["name"] for t in req["tools"]) + ")")
    else:
        out += [json.dumps(t) for t in req["tools"]]
        seen[tkey] = th
    out.append("--- MESSAGES ---")
    for i, m in enumerate(req["messages"]):
        if m["type"] == "system":
            key, h = req["role"] + ":system", hashlib.sha1(m["content"].encode()).hexdigest()
            if seen.get(key) == h:
                out.append("[system] (same system prompt as your previous request in this role)")
                continue
            seen[key] = h
        head = f"[{m['type']}" + (f" {m['tool_name']}" if m.get("tool_name") else "") + "]"
        out.append(head + " " + m["content"] + (f"\n  tool_calls: {json.dumps(m['tool_calls'])}" if m.get("tool_calls") else ""))
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(out))
    json.dump(seen, open(seen_path, "w"))  # after printing, so a failed print never hides the system prompt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "next"])
    ap.add_argument("--bridge", required=True)
    ap.add_argument("--sim")
    ap.add_argument("--track", default="B2")
    ap.add_argument("--b0-summary", default=None,
                    help="run: B0 summary for the reference and noise band (default: SIM/b0_summary.json)")
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--cooldown", type=float, default=60, help="seconds between training runs (heat)")
    ap.add_argument("--max-gpu-c", type=float, default=0,
                    help="GPU temperature limit, e.g. 68; 0 = off (a pause uses up the 8-minute training budget)")
    ap.add_argument("--critic", default="bridge", choices=["bridge", "api"], help="who answers the critic role")
    ap.add_argument("--lit-calls", type=int, default=4, help="literature calls between runs; 0 = literature off")
    a = ap.parse_args()
    os.makedirs(a.bridge, exist_ok=True)
    run(a) if a.cmd == "run" else next_request(a)
