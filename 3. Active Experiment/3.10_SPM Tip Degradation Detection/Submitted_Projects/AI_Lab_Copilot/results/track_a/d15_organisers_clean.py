"""False alarms on 3000 fresh clean scans of the organisers' simulator: the one condition candidate N1 of d12_combined.py failed.

    F:/Anaconda/envs/microhack/python.exe results/track_a/d15_organisers_clean.py

That condition (change against model_v2 at most +3 points at the upper 95 % limit) failed at +1.8 [-0.0, +3.5] on 455 scans,
too few to settle 3 points. Fixed before this run: the same condition on these scans alone, drawn like the list of the round
(same kinds, both pixel sizes), seeds 18,000,000 + i, nothing pooled with the 455. Levels unchanged. This measures, it does not
change the verdict of the round: that stays "not met"; the users decide with this number beside it.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import d12_combined as m  # first: sets the DLL folder
from d12_combined import d, is_sparse, measure_scan, np, s7

NAME, N = "organisers_clean", 3000
d.BASES[NAME] = 18_000_000
d.datasets.LISTS.setdefault(NAME, {"base": 18_000_000, "n": N, "kinds": m._OLD, "classes": (0,)})
D2 = d.OUT
d.MODELS |= {"C": d.MODELS["v1"].with_name("model_v2.npz"), "S3": D2 / "sparse" / "model_S3.npz", "N1": D2 / "combined" / "model_N1.npz"}
_models: dict = {}


def job(i: int) -> tuple[dict, dict]:
    """Final p_deg of every model on one clean scan."""
    lab = d.datasets.label(NAME, i)
    scan = d.datasets.generate(lab)
    F = measure_scan(scan["height_trace"], scan["height_retrace"], lab["pixel_size_nm"]).astype(np.float32)
    out = {}
    for name in ("v1", "C", "S3", "N1"):
        if name not in _models:
            _models[name] = d.read_model(name)
        d._MODEL.clear(), d._MODEL.update(_models[name])
        out[name] = float(m.score((F, float(lab["pixel_size_nm"])))[0][-1])
    return {k: lab[k] for k in ("sample_category", "pixel_size_nm", "seed")}, out


def main() -> None:
    tau = {"v1": 0.886, "C": 0.88835, "S3": json.loads((D2 / "sparse" / "verdict.json").read_text())["levels"]["S3"]["pooled"],
           "N1": json.loads((D2 / "combined" / "verdict.json").read_text())["level"]}
    with ProcessPoolExecutor(10) as pool:
        res = list(pool.map(job, range(N), chunksize=10))
    sp, px = is_sparse([r[0] for r in res]), np.array([r[0]["pixel_size_nm"] for r in res])
    hit = {k: np.array([r[1][k] >= tau[k] for r in res]) for k in tau}
    out = ["| Clean scans, organisers' simulator | " + " | ".join(f"{k} at {v:.5f}" for k, v in tau.items()) + " | N1 minus model_v2 (C), points |", "|---|---|---|---|---|---|"]
    for name, g in (("all", sp | ~sp), ("dense", ~sp), ("sparse", sp), ("1 nm/px", px == 1), ("5 nm/px", px == 5)):
        n, a, b = int(g.sum()), hit["C"][g], hit["N1"][g]
        diff = [100 * v for v in s7.paired_diff(int((b & ~a).sum()), int((a & ~b).sum()), n)]
        ci = lambda h: "{:.1f} % [{:.1f}, {:.1f}]".format(100 * h[g].mean(), *(100 * v for v in s7.wilson(int(h[g].sum()), n)))
        out.append(f"| {name}, {n} | " + " | ".join(ci(hit[k]) for k in tau) + f" | {diff[0]:+.1f} [{diff[1]:+.1f}, {diff[2]:+.1f}], p {s7.sign_p(int((b & ~a).sum()), int((a & ~b).sum())):.3f} |")
    (D2 / "d15_organisers_clean.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
