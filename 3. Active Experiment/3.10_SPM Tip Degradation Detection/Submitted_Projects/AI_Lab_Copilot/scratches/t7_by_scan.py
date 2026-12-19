"""Track T: t7 result per window -> 95 % range resampled over SCANS, and breakdown by scene and pixel size (saved weights,
same real set as the run; no training)."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_synth_double as t5
import t7_separable as t7

if __name__ == "__main__":
    real, info = t7.real_eval(["tune", "tune_sparse", "train", "train_sparse"])
    assert info["windows"] == 1081, info
    net = t5.Net().to(t5.DEV)
    net.load_state_dict(torch.load(t5.RUNS / "t7_separable.pt", weights_only=True)["model"]); net.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(real["px"]), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits.append(net(real["x"][i:i + 64].to(t5.DEV).float(), real["px"][i:i + 64].to(t5.DEV))[0].float().cpu())
    a = torch.cat(logits).argmax(1)
    pu, pv = (a % t5.NX - t5.NX // 2) * t5.BIN, (a // t5.NX - t5.NY // 2) * t5.BIN
    hit = (torch.hypot(pu - real["du"], pv - real["dv"]) <= 5).numpy()
    mir = (torch.hypot(pu + real["du"], pv + real["dv"]) <= 5).numpy()
    scans = np.unique(real["scan"]); idx = {s: np.flatnonzero(real["scan"] == s) for s in scans}
    rng = np.random.default_rng(0)
    def boot(sel):
        ss = [s for s in scans if sel[idx[s]].any()]
        v = []
        for _ in range(4000):
            pick = np.concatenate([idx[s][sel[idx[s]]] for s in rng.choice(ss, len(ss))])
            v.append((hit[pick].mean(), mir[pick].mean()))
        v = np.array(v)
        return {"windows": int(sel.sum()), "scans": len(ss), "within_5nm": float(hit[sel].mean()), "mirrored": float(mir[sel].mean()),
                "within_95": np.percentile(v[:, 0], [2.5, 97.5]).round(3).tolist(), "mirrored_95": np.percentile(v[:, 1], [2.5, 97.5]).round(3).tolist(),
                "scans_with_any_hit": int(sum(hit[idx[s][sel[idx[s]]]].any() for s in ss))}
    res = {"all": boot(np.ones(len(hit), bool))}
    for p in (1.0, 5.0):
        res[f"{p:g} nm/px"] = boot((real["px"] == p).numpy())
    for c in t7.THIN:
        sel = real["cat"] == c
        if sel.any():
            res[c] = boot(sel)
    for k, v in res.items():
        print(f"{k}: {v['within_5nm']:.0%} within 5 nm (95 % over scans {v['within_95'][0]:.0%}-{v['within_95'][1]:.0%}), mirrored {v['mirrored']:.0%} "
              f"({v['mirrored_95'][0]:.0%}-{v['mirrored_95'][1]:.0%}); {v['windows']} windows, {v['scans']} scans, {v['scans_with_any_hit']} scans with a hit", flush=True)
    (t5.ROOT / "results/track_t/t7_by_scan.json").write_text(json.dumps(res, indent=1))
