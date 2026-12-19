"""Official table at one alarm level, with the tip estimates behind the REAL alarm: constant, Villarrubia, track T's network.

    F:/Anaconda/Scripts/conda.exe run -n microhack --no-capture-output python results/track_a/d16_tip_table.py [MODEL.npz] [--quick]

Scans: the 40 damaged official val scans, and the first 240 damaged organisers' scans of mix_final4 (seeds from 17 million: used
for no fit, level or choice of the alarm, and not in track T's lists). The alarm line is the detector's own, at its one level;
without an alarm the scan is one segment and every method returns 2 nm. Methods after the alarm, all through
`segment_tip.reconstruct`: "constant" = an 18 nm cone, "Villarrubia" = the present method, "network" = track T's block_estimate.
  official      radius RMSE (classes 1-2) and surface RMSE as `copilot.official.scoring`; "no correction" = mean of both passes
  tip shape     rms height difference to the true tip, apexes aligned, down to the scene's relief (as t3_tip_removed.py), per block
                of 128 lines after the alarm and the true onset; mean over the blocks of a scan
Writes <data>/d2/d16_<model>.json and .md.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import d12_combined as m  # first: sets the DLL folder
from d12_combined import d, np

from copilot.contracts import TipMap, TipParams, render_tip
from copilot.detect import segment_tip as st, tip_event as te
from copilot.official import scoring
from copilot.tip import villarrubia

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
MODEL = ARGS[0] if ARGS else str(te.MODEL)
METHODS = ("constant", "Villarrubia", "network")


def constant(trace, retrace, first, last, split, px) -> TipMap:
    tip = render_tip(TipParams(radius_nm=st.FALLBACK_NM), px, (40, 72)).astype(np.float32)
    return TipMap(line=last - 1, first_line=first, pixel_size_nm=px, kernel=tip, valid_depth_nm=1000.0, radius_nm=st.FALLBACK_NM)


def shape_error(tip: np.ndarray, true: np.ndarray, relief: float) -> float:
    """rms height difference on the common centred area, both cut at the relief."""
    h = [min(a, b) // 2 for a, b in zip(tip.shape, true.shape)]
    cut = lambda k: np.maximum(k[tuple(slice(n // 2 - j, n // 2 + j + 1) for n, j in zip(k.shape, h))], -relief)
    a, b = cut(tip), cut(true)
    use = (a > -relief) | (b > -relief)
    return float(np.sqrt(np.mean((a - b)[use] ** 2))) if use.any() else 0.0


def job(key: tuple[str, int]) -> dict:
    """All numbers of one damaged scan."""
    from evaluation import metrics
    from copilot.learned.tip_map import block_estimate
    name, i = key
    datasets = d.datasets
    _, tips, _ = datasets._sim()
    if name == "val":
        entry = scoring.load_entries("val")[i]
        t, r, info = scoring.load_scan(entry)
        lab = entry["labels"]
        surface = datasets.generate(lab)["true_surface"] if lab["sample_source"] == "analytic" else None
    else:
        lab = datasets.label(name, i)
        scan = datasets.generate(lab)
        t, r, surface = scan["height_trace"], scan["height_retrace"], scan["true_surface"]
        info = {"pixel_size_nm": lab["pixel_size_nm"], "n_columns": t.shape[1]}
    px, on = float(lab["pixel_size_nm"]), int(lab["onset_line"])
    det = te.TipEventDetector(info, model=MODEL)
    for y in range(t.shape[0]):
        det.step(y, t[y], r[y])
    split = det._alarm if det._alarm >= 0 else t.shape[0]
    schedule = tips.tip_schedule(tips.CLASSES[lab["degradation_class"]], on, **lab["tip_params"])
    radius = np.array([max(s.radius_nm, s.plateau_radius_nm) for s in schedule])
    t, r = t.astype(np.float64), r.astype(np.float64)
    seen = []  # the network's maps, kept for the shape error

    def network(*args):
        seen.append(block_estimate(*args))
        return seen[-1]

    row = dict(list=name, i=i, cls=lab["degradation_class"], kind=lab["sample_category"], px=px, onset=on, alarm=det._alarm, radius={}, surface={}, tip={})
    if surface is not None:
        row["surface"]["no correction"] = metrics.surface_rmse(0.5 * (t + r), surface, on)
    for method, f in zip(METHODS, (constant, None, network)):
        out = st.reconstruct(t, r, split, px, f)
        if row["cls"] in metrics.RADIUS_CLASSES:
            row["radius"][method] = metrics.radius_rmse(out["tip_radius_per_line"], radius, on)
        if surface is not None:
            row["surface"][method] = metrics.surface_rmse(out["surface"], surface, on)
    if surface is not None and split < t.shape[0]:
        image = st.level_image(t, r)
        sigma = float(np.median([st.combine_channels(a, b)[1] for a, b in zip(t[::8], r[::8])]))
        h, step = max(2, round(st.HALF_NM / px)), villarrubia.default_step(image)
        errors = {k: [] for k in ("nominal", *METHODS)}
        for (a, b), tip_map in zip(st.segments(t.shape[0], split)[1:], seen):
            if a < on:
                continue
            relief = float(np.ptp(surface[a:b]))
            true = render_tip(TipParams.from_auburn(schedule[b - 1]), px, (40, 72))
            errors["nominal"].append(shape_error(render_tip(TipParams(), px, (40, 72)), true, relief))
            errors["constant"].append(shape_error(constant(t, r, a, b, split, px).kernel, true, relief))
            errors["Villarrubia"].append(shape_error(villarrubia.estimate_tip(image[a:b], 2 * h + 1, max(st.THRESH_SIGMAS * sigma, 1e-6), height_step=step)[0], true, relief))
            errors["network"].append(shape_error(tip_map.eroding_kernel(), true, relief) if tip_map is not None else errors["nominal"][-1])
        row["tip"] = {k: float(np.mean(v)) for k, v in errors.items() if v}
    return row


def main() -> None:
    quick = "--quick" in sys.argv
    val = [i for i, e in enumerate(scoring.load_entries("val")) if e["labels"]["degradation_class"]]
    fresh = [i for i in range(m.NEW["mix_final4"][1]) if (lab := d.make_label("mix_final4", i))["recorder"] == "official" and lab["degradation_class"]][:240]
    keys = [("val", i) for i in val[: 4 if quick else None]] + [("mix_final4", i) for i in fresh[: 4 if quick else None]]
    t0 = time.time()
    with ProcessPoolExecutor(4 if quick else 8) as pool:
        rows = []
        for row in pool.map(job, keys):
            rows.append(row)
            if len(rows) % 40 == 0:
                print(f"{len(rows)} of {len(keys)}, {time.time() - t0:.0f} s", flush=True)
    name = d.Path(MODEL).stem
    tau = te.load_model(MODEL)["tau"]
    rng = np.random.default_rng(0)

    def cell(v: list[float], stat=np.mean) -> str:
        if not v:
            return "-"
        v = np.array(v)
        lo, hi = np.percentile([stat(rng.choice(v, v.size)) for _ in range(2000)], (2.5, 97.5))
        return f"{stat(v):.2f} [{lo:.2f}, {hi:.2f}]"

    out = [f"# Tip estimates behind the real alarm: {name} at {tau:.5f}", ""]
    for title, pick in (("official val, 40 damaged scans", lambda r: r["list"] == "val"), ("240 fresh organisers' scans", lambda r: r["list"] != "val"),
                        ("fresh, dense", lambda r: r["list"] != "val" and r["kind"] not in m.SPARSE_KINDS), ("fresh, sparse", lambda r: r["kind"] in m.SPARSE_KINDS)):
        s = [r for r in rows if pick(r)]
        out += [f"## {title}", "", "| Method | radius RMSE classes 1-2, mean | median | surface RMSE, mean | median | tip-shape error after the alarm, median |", "|---|---|---|---|---|---|"]
        for k in ("no correction", "nominal", *METHODS):
            get = lambda part: [r[part][k] for r in s if k in r[part]]
            out.append(f"| {k} | {cell(get('radius'))} | {cell(get('radius'), np.median)} | {cell(get('surface'))} | {cell(get('surface'), np.median)} | {cell(get('tip'), np.median)} |")
        out.append("")
        for part, a, b in (("radius", "network", "constant"), ("radius", "network", "Villarrubia"), ("surface", "network", "Villarrubia"), ("surface", "network", "no correction"), ("tip", "network", "Villarrubia")):
            for label, cls in (("all", (1, 2, 3, 4)), ("double tips", (3,))):
                v = [r[part][a] - r[part][b] for r in s if a in r[part] and b in r[part] and r["cls"] in cls]
                if v:
                    out.append(f"- {part}, {label}: {a} minus {b}, mean {cell(v)}, n {len(v)}, better in {sum(x < 0 for x in v)}, worse in {sum(x > 0 for x in v)}")
        out.append("")
    path = d.OUT / f"d16_{name}{'_quick' if quick else ''}"
    path.with_suffix(".json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    path.with_suffix(".md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
