"""Operator-screen view of the recorded run, for the video.

Replays the run recorded by capture.py (same task and seed) on a fresh harness session and grabs what a
microscopist would see on the live screen, at the final pixel size, after each decision:
start (initial defocus and astigmatism), focus set, stigmator set, exposure set. These display frames are
not part of the scored run; the scored frames are the ones in CAP.npz.

    python docs/video/live.py CAP.npz LIVE.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "MLM3_Challenges"))

from mlm3.sem import open_session                                      # noqa: E402
from sem_s1.profile import load_instrument                             # noqa: E402
from sem_s1.scope import Scope                                         # noqa: E402

cap = np.load(sys.argv[1])
log = json.loads(str(cap["log"]))
task, seed = str(cap["task"]), int(cap["seed"])
sets = [e for e in log if e["call"] == "Set"]
last = lambda name: float([e["value"] for e in sets if e["arg"] == name][-1])

s = open_session(task, seed=seed, prefer="harness")
sc = Scope(s.twin, load_instrument())
wd0 = sc.get("AP_WD")
i0 = sc.get("AP_IPROBE")
w_focus = float(cap["fit"][0])
view = dict(store="1024 * 768", mag=last("AP_MAG"), rate=2)

sc.set("DP_IMAGE_STORE", view["store"])
sc.set("AP_MAG", view["mag"])
sc.scan_rate(view["rate"])
frames, states = [], []


def grab(label):
    frames.append(sc.grab().astype(np.float32))
    states.append(dict(label=label, wd=sc.get("AP_WD"), stig_x=sc.get("AP_STIG_X"), stig_y=sc.get("AP_STIG_Y"),
                       iprobe=sc.get("AP_IPROBE"), mag=sc.get("AP_MAG")))


grab("start")
sc.set("AP_WD", w_focus)
grab("focus set")
sc.set("AP_STIG_X", last("AP_STIG_X"))
sc.set("AP_STIG_Y", last("AP_STIG_Y"))
grab("stigmator set")
sc.set("AP_IPROBE", last("AP_IPROBE"))
sc.set("AP_WD", last("AP_WD"))
grab("exposure set")
np.savez_compressed(sys.argv[2], frames=np.array(frames), states=json.dumps(states), wd0=wd0, i0=i0)
for st in states:
    print(st)
