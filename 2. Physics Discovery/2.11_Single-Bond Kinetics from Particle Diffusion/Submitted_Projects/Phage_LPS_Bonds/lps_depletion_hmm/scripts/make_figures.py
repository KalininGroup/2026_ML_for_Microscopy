"""WP9/WP10 figures F1–F15 and the animated track, drawn by ``bondkin.viz``.

    scripts/py scripts/make_figures.py [--only F2 F5 ...] [--publish] [--animation]

Every figure is saved under results/figures/ (generated, not versioned). ``--publish`` also
writes the copy the documents link to, under docs/figures/ (versioned). ``--animation`` renders
the animated version of F3 (docs/figures/F3_track.gif; about 20 s).

F1 pipeline; F2 mobility ladder (WP2 fits on the bond examples); F3 one bond-example track (path,
step length, inferred and true k); F4 LPS depletion from the binding clock, with the landing
clock as the rejected alternative; F5 Bayes ceiling (organisers' score.py outputs of the twins
and the real examples); F6 bond posterior calibration and interval coverage; F7 identifiability
atlas (run_atlas.py); F8 the submitted parameters per movie by class with 90 % intervals;
F9 scores on the examples per version; F10 ablation; F11 δ per movie; F12 bond events;
F13 evidence for N; F14 c(T) of every movie by class; F15 answered share of cleavage by class.
Inputs: results/tables/ and data/processed/ (posteriors v4, profiles v2c and v4p18).
Deterministic (jitter seed 20261217).
"""

from __future__ import annotations

import argparse

import bondkin
from bondkin import viz

FIG = bondkin.REPO_ROOT / "results" / "figures"
PUBLISHED = bondkin.REPO_ROOT / "docs" / "figures"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*", default=None, help="figure ids, e.g. F2 F5 F14")
    ap.add_argument("--publish", action="store_true",
                    help="also write the versioned copies under docs/figures/")
    ap.add_argument("--animation", action="store_true",
                    help="render docs/figures/F3_track.gif (animated F3)")
    args = ap.parse_args(argv)
    for name, fn in viz.FIGURES.items():
        if args.only is not None and name.split("_")[0] not in args.only:
            continue
        png = viz.to_png(fn())
        for folder in (FIG, PUBLISHED) if args.publish else (FIG,):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{name}.png").write_bytes(png)
            print(f"wrote {(folder / name).relative_to(bondkin.REPO_ROOT)}.png")
    if args.animation:
        out = viz.animate_track(PUBLISHED / "F3_track.gif")
        print(f"wrote {out.relative_to(bondkin.REPO_ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
