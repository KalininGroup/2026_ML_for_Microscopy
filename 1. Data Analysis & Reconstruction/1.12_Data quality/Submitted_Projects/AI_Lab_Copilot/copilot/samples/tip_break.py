"""Scans in which the tip breaks in the middle of a line, each with a twin without the break.

    from copilot.samples.tip_break import N_SCANS, make
    scan = make(3)                      # or make(3, broken=False): same surface, noise seed and settings, old tip throughout
    for rec in scan["records"]: ...     # contracts.LineRecord, both height and error channels
    scan["truth"]                       # {"line", "pass", "pixel", "kind", "visible_px"}; None for the twin
    scan["header"]                      # contracts.ScanHeader; says nothing about the break

    conda run -n microhack python -m copilot.samples.tip_break                  # self-check
    conda run -n microhack python -m copilot.samples.tip_break --out DIR        # all 40 scans as .npz (about 8 MB each)

The scan is our feedback loop at constant speed with the standard loop and noise settings, 1024 x 1024 px. Pixels
recorded before the break see the old tip, the break pixel and all later ones the new tip; the retrace runs from right
to left. `visible_px` counts the pixels of the break line at which the contact heights of the two passes differ by more
than 0.3 nm: with 0 the break line itself holds no sign of the break (flat ground, or a change too small to show), and
no method can find it there. Scans are not selected for it. A break in the trace leaves the pixels left of it to the old tip in the trace only, and a break in the
retrace leaves the whole trace and the pixels right of it in the retrace to the old tip.

Surfaces, tips, line rates and break lines come from the generators of `copilot.official.datasets` (dense kinds for even
entries, sparse ones for odd entries); the onset line of the label is the break line. Kinds: fracture, double tip,
debris; blunting is gradual and has no break pixel. Seeds 7,070,000 + i, in track B's reserved range: not for training.
Not modelled: a fracture shortens the tip, which on a real instrument also shifts the height at the break. The scans
hold the change of shape only, which makes them harder than a real break would probably be.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from copilot.contracts import CLASSES
from copilot.official import datasets
from copilot.official.sparse import SPARSE_KINDS
from copilot.samples.scan import TipBreak, break_images
from copilot.sim.world import SimWorld

N_SCANS = 20
SEED0 = 7_070_000
FIRST_BREAK = 110                                         # the tip alarm is silent before line 103
DENSE, SPARSE = "tip_break_dense", "tip_break_sparse"
for _name, _base, _kinds in ((DENSE, SEED0, None), (SPARSE, SEED0 + 5_000, SPARSE_KINDS)):
    datasets.LISTS.setdefault(_name, {"base": _base, "n": 5_000, "classes": (2, 3, 4)}
                              | ({"kinds": _kinds} if _kinds else {}))


def entry(i: int) -> tuple[dict, TipBreak]:
    """(label, break) of scan i. Dense and sparse alternate; class, pixel size and pass vary independently."""
    name, j = (DENSE, SPARSE)[i % 2], i // 2
    n_kinds = len(datasets.LISTS[name].get("kinds", range(6)))
    k = 6 * (j % n_kinds) + 3 * (j % 2) + j % 3           # label() cycles class, then pixel size, then surface kind
    labs = (datasets.label(name, k + 6 * n_kinds * rep) for rep in range(i, i + 50))
    lab = next(x for x in labs if x["onset_line"] >= FIRST_BREAK)
    rng = np.random.default_rng([lab["seed"], 1])
    pixel = int(rng.integers(datasets.N // 10, datasets.N - datasets.N // 10))
    return lab, TipBreak(int(lab["onset_line"]), ("trace", "retrace")[(j // 2 + i) % 2], pixel,
                         CLASSES[lab["degradation_class"]])


def make(i: int, broken: bool = True) -> dict:
    """Scan i with the break, or its twin without it."""
    from copilot.sim.afm_sim import auburn_ideal

    lab, brk = entry(i)
    surfaces, tips, _ = datasets._sim()
    px, kind = float(lab["pixel_size_nm"]), tips.CLASSES[lab["degradation_class"]]
    if lab["sample_source"] == "sparse":
        from copilot.official.sparse import sparse_surface
        surface = sparse_surface(lab["sample_category"], seed=lab["surface_seed"], pixel_size_nm=px)
    else:
        surface = surfaces.generate_surface(lab["sample_category"], seed=lab["surface_seed"], pixel_size_nm=px)
    schedule = tips.tip_schedule(kind, brk.line, **lab["tip_params"])
    n = len(schedule)
    ideal, rows = auburn_ideal(surface, [schedule[0]] * n, px).astype(np.float64), None
    if broken:
        assert schedule[brk.line] == schedule[-1] and schedule[brk.line - 1] == schedule[0]
        ideal, rows = break_images(ideal, auburn_ideal(surface, [schedule[-1]] * n, px), brk)
    world = SimWorld(ideal, pixel_size_nm=px, line_rate_hz=float(lab["line_rate_hz"]), scan_seed=int(lab["seed"]),
                     scan_id=f"scan_{i:02d}{'a' if broken else 'b'}", retrace_rows=rows)
    records = []
    while (rec := world.step()) is not None:
        records.append(rec)
    return {"header": world.header, "records": records, "ideal": ideal, "retrace_rows": rows or {},
            "sample": lab["sample_category"], "source": lab["sample_source"],
            "truth": {"line": brk.line, "pass": brk.scan_pass, "pixel": brk.pixel, "kind": brk.kind,
                      "visible_px": int((np.abs(ideal[brk.line] - rows[brk.line]) > 0.3).sum())} if broken else None}


def _self_check() -> int:
    labs = [entry(i) for i in range(N_SCANS)]
    count = lambda f: {k: sum(f(l, b) == k for l, b in labs) for k in sorted({f(l, b) for l, b in labs}, key=str)}
    for text, f in (("pass", lambda l, b: b.scan_pass), ("kind", lambda l, b: b.kind), ("source", lambda l, b: l["sample_source"]),
                    ("nm/px", lambda l, b: l["pixel_size_nm"]), ("sample", lambda l, b: l["sample_category"])):
        print(f"     {text}: {count(f)}")
    assert len({l["seed"] for l, _ in labs}) == N_SCANS and min(b.line for _, b in labs) >= FIRST_BREAK
    for f in (lambda l, b: b.scan_pass, lambda l, b: l["sample_source"], lambda l, b: l["pixel_size_nm"]):
        assert set(count(f).values()) == {N_SCANS // 2}
    # 1. which pixel sees which tip, on constant images
    old, new = np.zeros((5, 8)), np.ones((5, 8))
    t, r = break_images(old, new, TipBreak(2, "trace", 3))
    assert t[:2].sum() == 0 and t[3:].all() and t[2].tolist() == [0, 0, 0, 1, 1, 1, 1, 1] and r[2].all()
    t, r = break_images(old, new, TipBreak(2, "retrace", 3))
    assert t[2].sum() == 0 and t[3:].all() and r[2].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
    print("ok   old tip before the break pixel in scan order, new tip from it on, retrace from right to left")
    # 2. the loop: an equal second row changes nothing; a different one changes only what is recorded later
    from copilot.sim.afm_sim import AFMSim
    row, high = np.linspace(0, 5, 256), np.linspace(0, 5, 256) + 4.0
    a, b, c = (AFMSim(scan_seed=3).scan_line(row, pixel_size_nm=1.0, line_rate_hz=1.0, h_retrace=x) for x in (None, row.copy(), high))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert np.array_equal(a["height_trace"], c["height_trace"])
    shift = c["height_retrace"] - a["height_retrace"]
    assert abs(np.median(shift) - 4.0) < 0.05
    print("ok   h_retrace equal to the row: bit-identical line; raised by 4 nm: same trace, retrace 4 nm higher")
    # 3. real scans: twins are identical before the break and differ after it
    for i in (0, 1, 2, 3):
        x, y = make(i), make(i, broken=False)
        k, p, way = x["truth"]["line"], x["truth"]["pixel"], x["truth"]["pass"]
        same = lambda u, v, name: np.array_equal(getattr(u, name), getattr(v, name))
        assert all(same(u, v, name) for u, v in zip(x["records"][:k], y["records"][:k])
                   for name in ("height_trace", "height_retrace", "error_trace", "error_retrace"))
        u, v = x["records"][k], y["records"][k]
        if way == "trace":                                # up to two pixels earlier: heights are interpolated between pixels
            assert np.array_equal(u.height_trace[:p - 2], v.height_trace[:p - 2])
        else:
            assert same(u, v, "height_trace") and np.array_equal(u.height_retrace[p + 3:], v.height_retrace[p + 3:])
        later = np.abs(x["ideal"][k + 1:] - y["ideal"][k + 1:]).mean()
        assert later > 0 and y["truth"] is None and "break" not in json.dumps(x["header"].meta)
        print(f"ok   scan {i} ({x['sample']}, {x['truth']}): twins identical before the break, contact height changes by {later:.3f} nm on average after it")
    print("all checks passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, help="write all scans and truth.json into this folder (outside the repo)")
    a = ap.parse_args()
    if a.out is None:
        return _self_check()
    a.out.mkdir(parents=True, exist_ok=True)
    truth = {}
    for i in range(N_SCANS):
        for broken in (True, False):
            s = make(i, broken)
            name = s["header"].scan_id
            np.savez_compressed(a.out / f"{name}.npz", pixel_size_nm=s["header"].pixel_size_nm,
                                **{k: np.stack([getattr(r, k) for r in s["records"]]).astype(np.float32)
                                   for k in ("height_trace", "height_retrace", "error_trace", "error_retrace")})
            truth[name] = {"twin_of": f"scan_{i:02d}{'b' if broken else 'a'}", "sample": s["sample"], "source": s["source"],
                           "pixel_size_nm": s["header"].pixel_size_nm, "line_rate_hz": s["header"].line_rate_hz, "break": s["truth"]}
            print(name, truth[name], flush=True)
    (a.out / "truth.json").write_text(json.dumps(truth, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
