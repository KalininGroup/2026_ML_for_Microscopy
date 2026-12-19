"""Run the remaining tries of one agent track (B2 or B3). Design: docs/t5-agent-design.md.

On the hub (real training, real LLM calls, real literature tool):
    MH3_ENV_FILE=~/.mh3.env python scripts/run_agent.py --track B2 --b0-summary results/split_v2/b0_summary.json

Dry run of the LLM side without the GPU (fake scores, logbook in a scratch folder, costs a few cents):
    python scripts/run_agent.py --track B3 --fake-run --results-dir /tmp/mh3_dry --b0-summary results/split_v2/b0_summary.json

--b0-summary is the B0 summary of the GPU this run trains on (scripts/summarize_track.py): its mean is
the reference and its std the noise band. A summary from another GPU stops the run before it starts.

The loop resumes from the track's logbook: run it again after a crash and it continues with the next try.
Then check the track: python scripts/check_track.py --track B2
"""

import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from mh3.agent.loop import SKILLS, TRIES, AgentLoop, b0_device, check_platform  # noqa: E402
from mh3.agent.loop_v2 import AgentLoopV2  # noqa: E402
from mh3.literature import LiteratureSession, load_env_file  # noqa: E402
from mh3.runner import RunResult  # noqa: E402


def fake_runner(config, track, seed=0, **kw):
    """No GPU: a random score near B0, so the LLM side can be tried end to end."""
    iou = 0.803 + random.gauss(0, 0.01)
    per = [{"id": f"f{i}", "iou_martensite": iou + random.gauss(0, 0.03), "frac_pred": 0.3 + random.gauss(0, 0.03),
            "frac_gt": 0.3 + random.gauss(0, 0.03)} for i in range(20)]
    return RunResult("fake", "ok", {"iou_martensite": iou, "frac_mae_pp": 3.0 + random.gauss(0, 0.3),
                                    "per_image": per}, 0.0, 0.0, None)


def local_device():
    """The local CUDA device name, or "cpu" (the same names train.py writes into train_meta.json).
    Read in a child process, so this long-lived process never touches CUDA (gpu_busy() watches it)."""
    probe = "import torch;print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
    try:
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"could not read the training device: {type(e).__name__}: {e}") from e
    lines = out.stdout.strip().splitlines()
    if out.returncode != 0 or not lines:
        raise RuntimeError(f"could not read the training device: {out.stderr.strip()[-500:] or 'no output'}")
    return lines[-1].strip()


def train_device(fake_run, probe=local_device):
    """The device this run trains on. The loop trains here (runner=None: mh3.runner.run_experiment), never
    on the remote worker. A fake run trains nowhere: None, and nothing is asked."""
    return None if fake_run else probe()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=True, choices=["B2", "B3"])
    ap.add_argument("--b0-summary", required=True,
                    help="B0 summary made on this run's GPU, e.g. results/split_v2/b0_summary.json (hub V100)")
    ap.add_argument("--loop", default="v2", choices=["v1", "v2"], help="v1 fixed pipeline, v2 free agent")
    ap.add_argument("--tries", type=int, default=TRIES)
    ap.add_argument("--cooldown", type=float, default=0, help="v2: seconds between training runs, so the GPU cools")
    ap.add_argument("--max-gpu-c", type=float, default=0,
                    help="v2: GPU temperature limit, e.g. 68; 0 = off (a pause uses up the 8-minute training budget)")
    ap.add_argument("--lit-calls", type=int, default=4, help="literature calls per try (team decision: 4)")
    ap.add_argument("--remote", action="store_true",
                    help="train on the remote worker (Colab; needs MH3_REMOTE_GPU and MH3_REMOTE_TOKEN), the agent stays here")
    ap.add_argument("--fake-run", action="store_true", help="fake training scores, no GPU")
    ap.add_argument("--no-literature", action="store_true", help="run without Nick's literature tool")
    ap.add_argument("--b2-model", default=None, help="override the single B2 model (decision D3)")
    ap.add_argument("--skills-dir", default=SKILLS)
    ap.add_argument("--results-dir", default=None, help="default: $MH3_RESULTS or results/")
    a = ap.parse_args()
    if a.fake_run and not a.results_dir:
        ap.error("--fake-run needs --results-dir, so fake rows never reach the real logbook")
    if not os.path.isfile(a.b0_summary):
        ap.error(f"--b0-summary {a.b0_summary} does not exist (make it with scripts/summarize_track.py)")

    load_env_file()  # MH3_ENV_FILE, then ./.env; never printed
    if a.remote and a.fake_run:
        ap.error("--remote and --fake-run exclude each other")
    if a.remote:
        from mh3.remote import remote_health, remote_runner
        health = remote_health()  # raises if the worker can't be reached: no try is used up
        if health.get("busy"):
            ap.error("the remote worker is busy: one GPU job at a time")
        device = health["gpu"]
        print(f"training on the remote worker: {device}", file=sys.stderr)
    else:
        device = train_device(a.fake_run)
    if b0_device(a.b0_summary) is None:
        print("B0 summary has no device: platform not checked", file=sys.stderr)
    check_platform(a.b0_summary, device)  # before the loop: a wrong reference must not cost a single try
    from mh3.literature import Settings
    lit = None if a.no_literature else LiteratureSession(a.track, settings=Settings(
        calls_per_try=a.lit_calls,
        # a dry run keeps its literature records in its own folder, not in the real results
        **({"results_dir": Path(a.results_dir) / "literature"} if a.results_dir else {})))
    from mh3.agent.trace import Tracer
    # prompts, tool results and every role's answers, next to the logbook (same file layout as the GUI)
    tracer = Tracer(os.path.join(a.results_dir or os.environ.get("MH3_RESULTS", "results"), "agent_traces",
                                 f"{a.track}-{time.strftime('%Y%m%d-%H%M%S')}.txt"))
    tracer.emit("platform", b0_summary=a.b0_summary, b0_device=b0_device(a.b0_summary), train_device=device)
    loop = (AgentLoopV2 if a.loop == "v2" else AgentLoop)(a.track, lit=lit, runner=fake_runner if a.fake_run else (remote_runner if a.remote else None), tries=a.tries,
                     b2_model=a.b2_model, results_dir=a.results_dir, summary_path=a.b0_summary,
                     skills_dir=a.skills_dir, tracer=tracer,
                     **({"cooldown_s": a.cooldown, "max_gpu_c": a.max_gpu_c} if a.loop == "v2" else {}))
    best = loop.run_track()
    print("best kept:", best["change"] if best else "none (nothing beat the reference)")


if __name__ == "__main__":
    main()
