"""Score one skill on the given seeds. Writes one JSON line per seed (so results survive a crash).

    python -m factory.bench skill.py tem_autofocus 7534 1,2,3 out.jsonl

For each seed: the kit's prepare -> the skill's run -> the kit's check.
prepare creates the same start state for each seed, whatever ran before (new kit).
Besides pass/fail and time, each line keeps the ground truth before and after the skill ran (before / after).
Only the factory (reflection, side-effect check) reads ground truth; the skill never gets it.

Pictures for the LLM agents, next to out (the skill does not know about them):
    seed<N>_seen.png        the images the skill took, in order (up to 12, evenly picked)
    seed<N>_positions.png   find_particles / raster_count: true particles against what the skill returned, in its frame
"""
import contextlib
import importlib.util
import io
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def score(runs):
    """Same formula as the kit's grader: success rate / (1 + mean seconds / 300)"""
    if not runs:
        return {"score": 0.0, "success_rate": 0.0, "mean_seconds": 0.0}
    rate = sum(r["ok"] for r in runs) / len(runs)
    sec = sum(r["seconds"] for r in runs) / len(runs)
    return {"score": rate / (1 + sec / 300), "success_rate": rate, "mean_seconds": round(sec, 1)}


def _plain(x):
    """Turn numpy values and the like into something JSON can hold."""
    return json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


def _load(path):
    spec = importlib.util.spec_from_file_location("skill", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- pictures for the LLM agents

TAKEN = []          # small copies of the images the skill took during the current seed


def watch_camera(microscope):
    """Wrap the image-taking methods so that every image the skill takes is also kept (small) in TAKEN."""
    cls = type(microscope.acquisition)
    for name in ("acquire_camera_image", "acquire_stem_image", "acquire_stem_images"):
        original = getattr(cls, name, None)
        if original is None:
            continue

        def wrapped(self, *a, _original=original, _name=name, **k):
            result = _original(self, *a, **k)
            for image in (result if isinstance(result, (list, tuple)) else [result]):
                data = np.asarray(getattr(image, "data", np.zeros((1, 1))), dtype=float)
                data = data if data.ndim == 2 else data.reshape(data.shape[0], -1)
                step = max(1, max(data.shape) // 256)
                TAKEN.append((_name.removeprefix("acquire_"), data.shape, data[::step, ::step]))
            return result
        setattr(cls, name, wrapped)


def draw_seen(file, seed):
    """seed<N>_seen.png: the images the skill took, in order."""
    import matplotlib.pyplot as plt
    if not TAKEN:
        return None
    picked = sorted(set(np.linspace(0, len(TAKEN) - 1, min(12, len(TAKEN))).round().astype(int)))
    cols = min(4, len(picked))
    rows = (len(picked) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, picked):
        kind, shape, small = TAKEN[i]
        lo, hi = np.percentile(small, [1, 99])
        ax.imshow(small, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1)
        ax.set_title(f"#{i + 1} {kind} {shape[0]}x{shape[1]}", fontsize=8)
    fig.suptitle(f"seed {seed}: the skill took {len(TAKEN)} images (showing {len(picked)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(file, dpi=80)
    plt.close(fig)
    return file.name


def draw_positions(file, kit, task, seed, params, truth, returned, details):
    """seed<N>_positions.png: the true particles (green circles: what counts as a match) against
    what the skill returned (red crosses), in the skill's own frame (the frame the grader uses)."""
    import matplotlib.pyplot as plt
    ox, oy = truth.get("offset_nm", (0.0, 0.0))
    found = [(float(v[0]), float(v[1])) for v in (returned or {}).get("positions_nm", []) if len(v) >= 2]
    fig, ax = plt.subplots(figsize=(7, 7))
    if task == "find_particles":
        cx, cy = truth["centre_nm"][0] + ox, truth["centre_nm"][1] + oy
        every = kit._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        wanted = [p for p in every if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
                  and params["aspect"][0] <= kit._aspect(p) <= params["aspect"][1]]
        ax.plot([p["x_nm"] - ox for p in every], [p["y_nm"] - oy for p in every], ".", color="0.75", ms=2,
                label="other particles")
        ax.add_patch(plt.Rectangle((cx - ox - 3000, cy - oy - 3000), 6000, 6000, fill=False, ls="--", color="0.5"))
        what = f"size {params['size_nm']} nm, aspect {params['aspect']}"
    else:
        x0, y0, x1, y1 = params["region_nm"]
        wanted = kit._particles("Au_on_holey_carbon", x0 + ox, y0 + oy, x1 + ox, y1 + oy)
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", color="0.5"))
        what = f"region {[round(v) for v in params['region_nm']]} nm"
    for p in wanted:
        ax.add_patch(plt.Circle((p["x_nm"] - ox, p["y_nm"] - oy), 0.5 * p["equivalent_diameter_nm"] + 5,
                                fill=False, color="green", lw=1))
    ax.plot([], [], "o", mfc="none", color="green", label=f"true, wanted ({len(wanted)})")
    if found:
        ax.plot(*zip(*found), "x", color="red", ms=5, label=f"returned by the skill ({len(found)})")
    ax.set_aspect("equal")
    ax.set_xlabel("x (nm, skill frame)")
    ax.set_ylabel("y (nm, skill frame)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"seed {seed}, {task}: {what}\n{json.dumps(_plain(details))[:110]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(file, dpi=90)
    plt.close(fig)
    return file.name


# ---------------------------------------------------------------- scoring

def main(path, task, port, seeds, out):
    from factory.twin import bench
    kit = bench()                          # the kit's grader (mlm3.skills)
    skill = _load(path)
    microscope = kit.connect(int(port))
    import matplotlib
    matplotlib.use("Agg")
    watch_camera(microscope)
    folder = Path(out).parent

    for seed in [int(s) for s in seeds.split(",")]:
        params, truth = kit.prepare(microscope, task, seed)
        before = kit.metrics(microscope)
        TAKEN.clear()
        printed, error, returned = io.StringIO(), None, {}
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(printed):
                returned = skill.run(microscope, **params)
        except Exception:
            error = traceback.format_exc(limit=-4)
        seconds = time.time() - t0
        after = kit.metrics(microscope)
        try:
            ok, details = kit.check(microscope, task, params, truth, returned)
        except Exception as ex:
            ok, details = False, {"check_error": repr(ex)}

        pictures = []
        try:                                # pictures are a help only: they must never break the scoring
            pictures.append(draw_seen(folder / f"seed{seed}_seen.png", seed))
            if task in ("find_particles", "raster_count"):
                pictures.append(draw_positions(folder / f"seed{seed}_positions.png", kit, task, seed, params, truth,
                                               returned if isinstance(returned, dict) else {}, details))
        except Exception as ex:
            pictures.append(f"(could not draw: {ex!r})")

        shown = _plain(returned) if isinstance(returned, dict) else {"returned": str(returned)[:500]}
        if len(shown.get("positions_nm", [])) > 10:        # particle lists are long: keep only the first ones
            shown["positions_nm"] = shown["positions_nm"][:10] + [f"... {len(shown['positions_nm'])} in all"]
        row = dict(seed=seed, ok=bool(ok), seconds=round(seconds, 1), check=_plain(details),
                   params=_plain(params), error=error, returned=shown, log=printed.getvalue()[-3000:],
                   before=_plain(before), after=_plain(after), pictures=[p for p in pictures if p])
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:6])
