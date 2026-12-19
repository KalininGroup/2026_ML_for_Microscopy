"""Case (g): interlaced raster, in invented worlds and on the other two samples.

The interlaced raster (find_it_measure_it.replay.interlaced) measures the even lines of the AFM frame, the EDS with
Wald stopping and the odd lines. The package replay measures it on brass, with 20 seeds. Here are the proofs with
more seeds and with the EDS↔SEM bridge shifted by 1 σ, and the proof on samples other than brass. The worlds include
the geometry and costs of brass, and invented phases, relief, BSD and counts, independent per seed; the noise
correlation between lines mimics that of the real AFM (0.75 in the neighboring line).

Criteria, written before running:
- winning is reaching the firm t90 first (the instant from which F1 ≥ 0.9 to the end) and having a lower average Brier
  in [0; end of the raster with stopping]; when neither reaches it, the average Brier decides;
- brass, 15 conditions (5 bridge positions, 3 displacements), seeds 300 to 399: interlaced wins the full raster and the
  raster with stopping in at least 80% of the seeds of each condition, with final Brier at most 0.01 above that of the
  raster with stopping;
- 60 invented worlds (seeds 300 to 359, 20 per correlation between BSD and relief): the same, in each group;
- no criterion, only published: the default plan with the same even lines;
- polymer and wire: half the lines gives the same relief class as all in at least 95% of the blocks. Polymer: at the
  threshold of 3 times the noise and at the median. Wire, without retrace and with a 0.12 µm pixel: the band and the
  block grow with the pixel, to have the same pixels as brass, and the median holds.

usage, from the project root: python -m studies.case_interlaced "<Datasets>"
"""

import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.config import load_config
from find_it_measure_it.pipeline import STAGES, Context
from find_it_measure_it.imaging import band_pass
from find_it_measure_it.plan import REPOSITION_SENSITIVITY_S, plan_stage
from find_it_measure_it.relief import BLOCK_UM, NOISE_FACTOR
from find_it_measure_it.replay import heuristic, scan_pass, prepare, reference, run_policy, eds_time_per_pixel
from find_it_measure_it.sensors.afm import BAND_UM, height_nm

CORRELATIONS = (0.0, 0.45, 0.65)
INTERLACED, STOPPING = "interlaced raster", "raster with stopping"
BRASS_PX_UM = 0.04816  # the AFM pixel of brass
FULL, PLAN, PLAN_EVEN_LINES = "full raster", "heuristic", "heuristic, even lines"
NAMES = (INTERLACED, STOPPING, FULL, PLAN, PLAN_EVEN_LINES)
POSITIONS = {
    "base": (0, 0),
    "+y": (0, 1),
    "-y": (0, -1),
    "+x": (1, 1),
    "-x": (1, -1),
}  # axis and sign of the 1 σ shift


def synthetic_world(base, seed, rho):
    """The geometry and costs of brass, with invented phases, relief, BSD and counts, independent per seed."""
    rng = np.random.default_rng(70_000 + seed)
    shape, px = base.trace_nm.shape, base.px_afm

    def smooth(L_um):
        c = ndi.gaussian_filter(rng.normal(size=shape), [L_um / p for p in px], mode="wrap")
        return (c - c.mean()) / c.std()

    u, v, phase = smooth(rng.uniform(0.7, 2.5)), smooth(rng.uniform(0.7, 2.5)), smooth(rng.uniform(0.7, 2.5))
    cu = phase < np.quantile(phase, rng.uniform(0.35, 0.65))
    s1, s2 = (tuple(f / p for p in px) for f in BAND_UM)
    everywhere = np.ones(shape, bool)
    # the correlation between instrument lines (real: 0.75 in noise and 0.83 in signal, in the neighboring line)
    Lr, Ls, noise = rng.uniform(0.8, 2.0), rng.uniform(1.0, 2.5), rng.uniform(0.8, 1.4)
    white_noise = lambda L: ndi.gaussian_filter(rng.normal(size=shape), L, mode="wrap")
    band = lambda: (lambda b: b / b.std())(band_pass(white_noise(Ls), everywhere, s1, s2))
    scale = noise / band_pass(white_noise(Lr), everywhere, s1, s2).std()
    sd = rng.uniform(0.4, 0.8)
    field_name = rho * u + np.sqrt(1 - rho**2) * v + rng.uniform(0, 1) * (cu - cu.mean())
    log_a = np.log(NOISE_FACTOR * noise) + sd * (field_name - np.quantile(field_name, rng.uniform(0.3, 0.7)))
    sign = np.exp(log_a) * band() + 30 * smooth(4.0)
    tr, rt = (sign + scale * white_noise(Lr) for _ in range(2))
    mean = lambda c: np.array([c[w][p].mean() for w, p in zip(base.window, base.footprint)])
    bsd = np.exp(0.5 * mean(u))
    bsd[rng.random(base.n) < 0.1] = np.nan
    frac_cu, zn = mean(cu.astype(float)), np.zeros_like(base.zn_px)
    total = rng.permutation(base.zn_px + base.cu_px)
    f = np.array([0.326, 0.384]) + rng.normal(0, 0.005, 2)
    for i, p in enumerate(base.block_px):
        cu_rich = rng.random(p.size) < frac_cu[i]
        zn[p] = rng.binomial(total[p], np.where(cu_rich, f[0], f[1]))
    return replace(base, bsd_order=bsd, zn_px=zn, cu_px=total - zn, trace_nm=tr, retrace_nm=rt, cache={})


def context(sample, data, n_stages=1):
    ctx = Context(sample, load_config(sample), Path(data), Path(tempfile.mkdtemp()))
    for stage in STAGES[sample][:n_stages]:
        stage(ctx)
    return ctx


def brass_worlds(data):
    """{position: (World, reference)}: the EDS↔SEM bridge at its original position and shifted \
        by 1 σ along each axis."""
    ctx = context("brass", data, STAGES["brass"].index(plan_stage) + 1)
    scene, bridge = ctx.scene, ("bsd_composition", "eds_cube")
    t, t_px, out = scene.transforms[bridge], eds_time_per_pixel(scene.channels["eds_cube"]), {}
    for name, (axis, sign) in POSITIONS.items():
        A = t.A.copy()
        A[axis, 2] += sign * np.sqrt(t.cov[2 + 3 * axis, 2 + 3 * axis])
        m = prepare(
            scene,
            {**scene.transforms, bridge: replace(t, A=A)},
            t_px,
            ctx.cfg.costs_s,
            ctx.results["plan"]["cost"]["relief_window"],
        )
        out[name] = (m, reference(m))
        for i in range(m.n):
            m.window_product(i, 2)  # the cache is ready for the processes
    return out


def plan_with_even_lines(knowledge, seed):
    """The default plan, with the pass of the even lines in place of the first AFM purchase."""
    scanned = False
    for action in heuristic(knowledge, knowledge.dc.world.bsd_order):
        if action[0] not in ("afm", "wait"):
            yield action
        elif not scanned:
            scanned = True
            yield from scan_pass(knowledge, 0)


def measure(m, ref, seed):
    """{strategy: (first-pass t90, firm t90, exact average Brier, final Brier, end)}."""
    runs = {n: run_policy(m, ref, n, seed) for n in NAMES[:-1]}
    runs[PLAN_EVEN_LINES] = run_policy(m, ref, PLAN, seed, generator=plan_with_even_lines)
    H, out = runs[STOPPING]["t_end"], {}
    for n, r in runs.items():
        t, v = np.array([e[0] for e in r["events"]]), np.array([e[1] for e in r["events"]])
        good = v[:, 2] >= 0.9
        settled = np.logical_and.accumulate(good[::-1])[::-1]
        area = (np.diff(np.append(np.minimum(t, H), H)) * v[:, 0]).sum() / H
        out[n] = (
            *(float(t[np.argmax(q)]) if q.any() else np.inf for q in (good, settled)),
            float(area),
            float(v[-1, 0]),
            r["t_end"],
        )
    return out


def measure_brass(worlds, case):
    position, displacement, seed = case
    m, ref = worlds[position]
    return measure(replace(m, reposition_s=displacement, cache=m.cache), ref, seed)


def measure_invented(worlds, seed):
    m = synthetic_world(worlds["base"][0], seed, CORRELATIONS[(seed - 300) // 20])
    return measure(m, reference(m), seed)


def beats(a, b):
    return (a[1] < b[1] or np.isinf(a[1]) and np.isinf(b[1])) and a[2] < b[2]


def show(title, g, medians=True):
    print(
        f"\n{title}: interlaced wins",
        "; ".join(f"{n} in {np.mean([beats(r[INTERLACED], r[n]) for r in g]):.2f}" for n in NAMES[1:]),
        f"| largest final Brier above stopping {max(r[INTERLACED][3] - r[STOPPING][3] for r in g):+.4f}",
    )
    for n in NAMES if medians else ():
        first, settled, brier, final, end = np.median([r[n] for r in g], axis=0)
        print(
            f"  {n:24s} F1 ≥ 0.9: first time {first:5.0f} s, firm {settled:5.0f} s; average Brier {brier:.4f}, "
            f"final {final:.4f}; end {end:5.0f} s"
        )


def half_the_lines(sample, data):
    """Whole AFM blocks with all lines and with even lines: the agreement of the relief class."""
    c = context(sample, data).scene.channels
    t, r = c["afm_trace" if sample == "polymer" else "afm_60"], c.get("afm_retrace")
    px, k = t.px_um, 1.0 if r else t.px_um[0] / BRASS_PX_UM
    heights = [height_nm(x) for x in (t, r) if x]
    ok = t.mask & r.mask if r else t.mask
    by, bx = 2 * round(k * BLOCK_UM / px[0] / 2), round(k * BLOCK_UM / px[1])
    my, mx = (int(np.ceil(k * BAND_UM[1] / p)) for p in px)
    my += my % 2
    blocks = [
        (y, x)
        for y in range(my, ok.shape[0] - by - my + 1, by)
        for x in range(mx, ok.shape[1] - bx - mx + 1, bx)
        if ok[y : y + by, x : x + bx].all()
    ]
    rms, noise = [], None
    for q in (1, 2):
        s = [(k * f / (px[0] * q), k * f / px[1]) for f in BAND_UM]
        b = [band_pass(a[::q], ok[::q], *s) for a in heights]
        rms.append(np.array([np.sqrt(np.mean(b[0][y // q : (y + by) // q, x : x + bx] ** 2)) for y, x in blocks]))
        if r and q == 1:
            d = np.concatenate([(b[0] - b[1])[y : y + by, x : x + bx].ravel() for y, x in blocks])
            noise = float(d.std() / np.sqrt(2))
    full, half = rms
    equal = lambda threshold: float(np.mean((full > threshold) == (half > threshold)))  # the same threshold in both
    return {
        "blocks": len(blocks),
        "at median": equal(np.median(full)),
        **(
            {
                "at threshold": equal(NOISE_FACTOR * noise),
                "above threshold": float(np.mean(full > NOISE_FACTOR * noise)),
            }
            if r
            else {}
        ),
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for sample in ("polymer", "wire"):
        print(
            f"{sample}, half the lines against all:",
            "; ".join(
                f"{k} {v:.3f}" if isinstance(v, float) else f"{v} {k}"
                for k, v in half_the_lines(sample, sys.argv[1]).items()
            ),
        )
    worlds = brass_worlds(sys.argv[1])
    cases = [(p, d, s) for p in POSITIONS for d in REPOSITION_SENSITIVITY_S for s in range(300, 400)]
    with ProcessPoolExecutor(16) as ex:
        invented = list(ex.map(partial(measure_invented, worlds), range(300, 360)))
        brass = list(ex.map(partial(measure_brass, worlds), cases, chunksize=25))
    for j, rho in enumerate(CORRELATIONS):
        show(f"invented worlds, correlation {rho}", invented[20 * j : 20 * j + 20])
    for k in range(0, len(cases), 100):
        position, d, _ = cases[k]
        show(f"brass, bridge {position}, displacement of {d:.0f} s", brass[k : k + 100], position == "base")
