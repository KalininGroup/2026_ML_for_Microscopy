"""What the C2 skills do to the beam: photograph the beam at two C2 intensities before and after each version.

    usage: .venv/bin/python docs/figures/make_c2_demo.py        (starts its own twin; development seed 167)

With an off-centre C2 aperture the beam centre moves when the C2 intensity changes; with a centred aperture the two
beams are concentric. The numbers under each panel are the twin's ground truth (the grader's metric; pass is < 0.01).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from factory.bench import _load          # noqa: E402
from factory.twin import bench, twin     # noqa: E402

SEED, TASK = 167, "center_c2_aperture"
RUN = ROOT / "results/factory_runs/1218-022033_center_c2_aperture_A"
VERSIONS = [("Day 1: score only\n(constant fitted to the old twin)", ROOT / "snapshots/1218_skills_v1/skills/center_c2_aperture.py"),
            ("Loop 1, try 1\n(first version from scratch)", RUN / "loop1/center_c2_aperture/try1/skill.py"),
            ("Submitted\n(Loop 2, try 1, passed the review)", ROOT / "skills/center_c2_aperture.py")]
OUT = Path(__file__).resolve().parent / "c2_before_after"


def two_beams(m):
    """Beam images at a converged and a spread C2 intensity (the start intensity is restored)."""
    from autoscript_tem_microscope_client.enumerations import CameraType
    start = m.optics.intensity
    images = []
    for step in (-0.012, 0.06):
        m.optics.intensity = start + step
        images.append(np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data, float))
    m.optics.intensity = start
    return images


def centre(image):
    mask = image > 0.5 * image.max()
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean(), mask


def main():
    kit = bench()
    panels = []
    with twin(slot=30) as port:
        m = kit.connect(int(port))
        for label, path in VERSIONS:
            skill = _load(path)
            params, truth = kit.prepare(m, TASK, SEED)
            if not panels:
                panels.append(("Before\n(aperture off-centre)", two_beams(m), kit.metrics(m), None))
                params, truth = kit.prepare(m, TASK, SEED)
            returned = skill.run(m, **params)
            ok, details = kit.check(m, TASK, params, truth, returned)
            panels.append((label, two_beams(m), kit.metrics(m), bool(ok)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, MUTED = "#0072B2", "#D55E00", "#222222", "#666666"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 4.3), dpi=200)
    record = []
    for ax, (label, (small, large), truth, ok) in zip(axes, panels):
        xs, ys, mask_s = centre(small)
        xl, yl, mask_l = centre(large)
        ax.imshow(np.zeros_like(small), cmap="gray", vmin=0, vmax=1)
        ax.contourf(mask_l.astype(float), levels=[0.5, 1.5], colors=["#BBBBBB"])
        ax.contour(mask_s.astype(float), levels=[0.5], colors=[BLUE], linewidths=2)
        ax.plot(xl, yl, "+", color="white", ms=12, mew=2)
        ax.plot(xs, ys, "x", color=BLUE, ms=9, mew=2)
        shift = float(np.hypot(xs - xl, ys - yl))
        verdict = "" if ok is None else ("   PASS" if ok else "   FAIL")
        ax.set_title(label, fontsize=10.5, color=INK)
        ax.set_xlabel(f"centre shift {shift:.1f} px\naperture error {truth['c2Aperture']:.3f}{verdict}\nbeam walk {truth['intensityWalk_nm']:.0f} nm",
                      fontsize=10, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
        record.append({"panel": label.replace("\n", " "), "centre_shift_px": round(shift, 2), "c2Aperture": truth["c2Aperture"],
                       "intensityWalk_nm": truth["intensityWalk_nm"], "ok": ok})
    fig.text(0.5, 0.02, "grey disc with white +: beam at spread C2 intensity.   blue outline with x: beam at converged C2 intensity.   "
             "Centred aperture: the two are concentric.   Pass: aperture error < 0.01.", ha="center", fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.24, wspace=0.05)
    for ext in ("png", "svg"):
        fig.savefig(f"{OUT}.{ext}", dpi=200)
    OUT.with_suffix(".json").write_text(json.dumps({"seed": SEED, "panels": record}, indent=1))
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
