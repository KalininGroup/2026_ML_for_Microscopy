"""Track T: t11's final weights on its real 1 nm test with PyTorch's transformer fast path OFF (supervisor's 18:15 entry)."""
import json, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.backends.mha.set_fastpath_enabled(False)
import t5_synth_double as t5, t9_overnight as t9, t11_view1nm as t11
if __name__ == "__main__":
    real, _ = t11.real_views(4)
    net = t9.Net().to(t11.DEV); net.load_state_dict(torch.load(t5.RUNS / "t11_view1nm_60000.pt", weights_only=True)["model"])
    out = {}
    for f, d in real.items():
        fd, h, m = t9.scores(t11.logits_of(net, d["x"], d["px"]).argmax(1), d["du"], d["dv"])
        out[f"view {f}x"] = {"found_within_5nm": float(h.mean()), "mirrored": float(m.mean()), "found": float(fd.mean())}
        print(f, out[f"view {f}x"], flush=True)
    (t5.ROOT / "results/track_t/t11_fastpath_off.json").write_text(json.dumps(out, indent=1))
