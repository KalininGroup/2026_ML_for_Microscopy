"""The v2 agent's tools as a command line, so any outside "brain" (a person, a Claude Code subagent) can drive
the real harness: same checks, same critic, same training runner, same keep rule, verdict and logbook.

    python scripts/agent_tools.py --sim DIR init                   # synthetic data + B0 reference (CPU, ~1 min)
    python scripts/agent_tools.py --sim DIR state
    python scripts/agent_tools.py --sim DIR run_experiment CARD.json
    python scripts/agent_tools.py --sim DIR inspect_errors 1
    python scripts/agent_tools.py --sim DIR finish "summary"

Simulation only: tiny synthetic images, 20 epochs on CPU, literature off (Nick's call cap lives in memory and
would reset between processes). The critic is a real LLM call (needs the API key; Haiku, under a cent).
"""

import argparse
import functools
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from mh3.agent.card import CardSet  # noqa: E402
from mh3.agent.loop_v2 import AgentLoopV2  # noqa: E402
from mh3.config import B0_CONFIG  # noqa: E402


def make_data(root):
    """Same synthetic data as tests/conftest.py: bright blobs are martensite, one corner is ignore."""
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(0)
    for d in ("images", "masks"):
        os.makedirs(os.path.join(root, "processed", d), exist_ok=True)
    ids = [str(i) for i in range(50)]
    yy, xx = np.mgrid[:256, :256]
    for sid in ids:
        mask = np.zeros((256, 256), np.uint8)
        for _ in range(int(rng.integers(2, 7))):
            cy, cx, r = rng.integers(30, 226, 2).tolist() + [int(rng.integers(6, 30))]
            mask[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 1
        image = (90 + 60 * mask + rng.normal(0, 18, mask.shape)).clip(0, 255).astype(np.uint8)
        mask[:8, :8] = 255
        Image.fromarray(image).save(os.path.join(root, "processed", "images", f"{sid}.png"))
        Image.fromarray(mask).save(os.path.join(root, "processed", "masks", f"{sid}.png"))
    split = {"train": ids[:40], "val": ids[40:48], "test": ids[48:], "seed": 0, "source": "synthetic", "notes": "sim"}
    with open(os.path.join(root, "split.json"), "w") as fh:
        json.dump(split, fh)


def _device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def runner_for(sim):
    """Simulation runner with a heat cap: training may use half the CPU cores (the child inherits these)."""
    from mh3.runner import run_experiment
    threads = str(max(1, (os.cpu_count() or 2) // 2))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = os.environ.get("MH3_SIM_THREADS", threads)
    return functools.partial(run_experiment, data_root=os.path.join(sim, "data"),
                             split_path=os.path.join(sim, "data", "split.json"), max_epochs=12, budget_s=150,
                             timeout_s=600, pretrained=True, device=os.environ.get("MH3_SIM_DEVICE", _device()),
                             wait_gpu=False, workers=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", required=True, help="simulation folder (data, runs, logbook, state)")
    ap.add_argument("--track", default="B2", choices=["B2", "B3"])
    ap.add_argument("--critic-model", default="claude-haiku-5-5")
    ap.add_argument("tool", choices=["init", "state", "run_experiment", "inspect_errors", "finish"])
    ap.add_argument("arg", nargs="?")
    a = ap.parse_args()
    sim = os.path.abspath(a.sim)
    summary = os.path.join(sim, "b0_summary.json")

    if a.tool == "init":
        make_data(os.path.join(sim, "data"))
        vals = []
        for seed in (0, 1):  # two seeds: the noise band is measured, not assumed
            while (temp := AgentLoopV2._gpu_temp()) is not None and temp >= 68:  # same heat gate as the agent
                print(f"GPU at {temp:.0f} C, waiting for < 68 C")
                __import__("time").sleep(30)
            res = runner_for(sim)(B0_CONFIG, "B0", seed=seed, results_dir=sim)
            if res.status != "ok":
                sys.exit(f"B0 failed: {res.error}")
            vals.append(res.val)
        s = {k: {"mean": (vals[0][k] + vals[1][k]) / 2, "std": max(abs(vals[0][k] - vals[1][k]) / 2 ** 0.5, 0.002),
                 "note": "sim, 2 seeds"} for k, v in vals[0].items() if isinstance(v, (int, float))}
        json.dump(s, open(summary, "w"), indent=1)
        print(f"B0 on synthetic data: martensite IoU {res.val['iou_martensite']:.3f}")
        return

    from mh3.literature import load_env_file
    load_env_file()
    state_path = os.path.join(sim, "state.json")
    st = json.load(open(state_path)) if os.path.exists(state_path) else {"finished": None, "revised": False}
    loop = AgentLoopV2(a.track, runner=runner_for(sim), results_dir=sim, summary_path=summary,
                       role_models={"critic": a.critic_model}, b2_model=a.critic_model, log=lambda m: None)
    from mh3._deps import read_rows
    loop.rows = read_rows(a.track, sim)
    loop.finished, loop.revised, loop.critiques, loop.rejected = st["finished"], st["revised"], [], []
    loop.calls0, loop.routes0, loop.t0 = 0, 0, __import__("time").perf_counter()
    tools = {t.name: t for t in loop._tools()}

    if a.tool == "state":
        out = tools["show_state"].invoke({})
    elif a.tool == "run_experiment":
        raw = json.load(open(a.arg)) if a.arg and os.path.exists(a.arg) else json.loads(a.arg or "{}")
        try:
            out = loop._run(CardSet(**raw))
        except Exception as e:  # pydantic validation: the same message the LLM would get from the tool
            out = f"Invalid card set, no run used: {e}"
    elif a.tool == "inspect_errors":
        out = tools["inspect_errors"].invoke({"run": int(a.arg)})
    else:
        out = tools["finish"].invoke({"summary": a.arg or ""})
    json.dump({"finished": loop.finished, "revised": loop.revised}, open(state_path, "w"))
    print(out)


if __name__ == "__main__":
    main()
