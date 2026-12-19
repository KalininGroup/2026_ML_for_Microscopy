"""Track T, for the supervisor's 16:20 / 16:45 questions (no training):
(A) t3's double-tip training windows (train / train_sparse, data.choose_windows of each double-tip scan, lines from the onset on):
    share by twin kind (separable / bulge / edge / nothing), 300 scans.
(B) t7 weights on synthetic separable windows of thin tune scenes: placement by shift length in PIXELS, per pixel size."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_synth_double as t5, t7_separable as t7, t9_overnight as t9
from copilot import contracts as c
from copilot.learned import data
from copilot.official import datasets

def kinds_of_scan(job):
    name, i = job
    lab = datasets.label(name, i)
    s = datasets.generate(lab); tw = datasets.generate(dict(lab, degradation_class=0, onset_line=-1))
    _, t, _ = datasets._sim()
    sched = t.tip_schedule(t.CLASSES[3], lab["onset_line"], **lab["tip_params"])
    px, out = lab["pixel_size_nm"], []
    for L, c0 in data.choose_windows(lab):
        if L < lab["onset_line"]:
            continue
        a = s["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64); b = tw["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64)
        lobe = c.TipParams.from_auburn(sched[L]).lobes[0]
        nc, nu = t7.copy_stats(torch.tensor(b)[None], torch.tensor(a)[None], [lobe.du_nm / px], [lobe.dv_nm / px])
        out.append(t9.kind_of(int(nc[0]), int(nu[0]), lab["sample_category"]))
    return out

if __name__ == "__main__":
    jobs = [(n, i) for n in ("train", "train_sparse") for i in range(datasets.LISTS[n]["n"]) if datasets.label(n, i)["degradation_class"] == 3]
    jobs = [jobs[k] for k in np.random.default_rng(0).choice(len(jobs), 300, replace=False)]
    ks = []
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(kinds_of_scan, jobs):
            ks += r
    ks = np.array(ks)
    print("(A) t3 double-tip training windows after the onset:", len(ks), {k: f"{(ks == k).mean():.0%}" for k in t9.KINDS}, flush=True)
    ex, ep, ec, en = t7.clean_pool(["tune", "tune_sparse"], [t5.W, t5.V], 20000, 1)
    synth, _ = t7.synth_eval(ex, ep, ec, 3000, 5)
    net = t5.Net().to(t5.DEV); net.load_state_dict(torch.load(t5.RUNS / "t7_separable.pt", weights_only=True)["model"]); net.eval()
    lo = []
    with torch.no_grad():
        for i in range(0, len(synth["px"]), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo.append(net(synth["x"][i:i + 64].to(t5.DEV).float(), synth["px"][i:i + 64].to(t5.DEV))[0].float().cpu())
    a = torch.cat(lo).argmax(1)
    pu, pv = (a % t5.NX - t5.NX // 2) * t5.BIN, (a // t5.NX - t5.NY // 2) * t5.BIN
    err = torch.hypot(pu - synth["du"], pv - synth["dv"]); dist_px = torch.hypot(synth["du"], synth["dv"]) / synth["px"]
    print("(B) t7 on synthetic separable windows, placement by shift length in pixels (within 1 px and within 5 nm):", flush=True)
    for p in (1.0, 5.0):
        for lo_, hi_ in ((0, 4), (4, 8), (8, 12), (12, 20), (20, 41)):
            s = (synth["px"] == p) & (dist_px >= lo_) & (dist_px < hi_)
            if s.sum() >= 10:
                print(f"  {p:g} nm/px, shift {lo_}-{hi_} px: n {int(s.sum())}, within 1 px {(err[s] <= p).float().mean():.0%}, within 5 nm {(err[s] <= 5).float().mean():.0%}", flush=True)
