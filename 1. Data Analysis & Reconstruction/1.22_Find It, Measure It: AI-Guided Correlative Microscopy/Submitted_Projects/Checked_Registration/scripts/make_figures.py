"""The key figures of the report, from the registered stacks and the class maps.

Reads only ``<derived_root>/stacks`` and ``<derived_root>/phases`` (written by
``build_stacks.py`` and ``classify_phases.py``); the raw data is not touched. Writes PNG files
and one ``figures.json`` (what each figure shows, the script its numbers come from, provenance).

1. ``fig1_registration_<field>.png``: BSD slope magnitude next to the AFM slope magnitude before
   and after the measured shift. For brass "before" is the package's feature alignment.
2. ``fig2_bsd_height_vs_afm.png``: brass, saved BSD shape-from-shading height against AFM.
3. ``fig3_class_maps.png``: SE image and material classes for brass, wire and polymer.
4. ``fig4_measurement_plan.png``: capture curves of the fixed score, "highest SE variance",
   random and oracle.

Quantum Design approved the public sharing of derived images and plots;
the raw files stay out of the repository.

Run:  PYTHONPATH=src python scripts/make_figures.py [--config config/default.yaml] [--out docs/figures]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from recommend_measurements import PRIMARY_RELIEF, TILE, fast_features

from corrscope import config as config_module
from corrscope import figures, provenance, recommend

BIN = 4  # SEM pixels per stack pixel (build_stacks.py)
REGISTRATION_FIELDS = {"brass": "package alignment", "polymer_fine": "stored coordinates", "polymer_broad": "stored coordinates"}
# title: stack, key of the class map, channel that orders the classes, names from its lowest mean
# to its highest, what the classes were made from. Which polymer class is PS is not known.
CLASS_FIELDS = {"Brass": ("brass", "classes_3x3", "eds_zn_share", ["lower Zn share", "higher Zn share"], "EDS Zn share"),
                "Wire, 60 µm": ("wire60", "classes", "eds_cu", ["Nb-rich", "mixed", "Cu-rich"], "EDS maps"),
                "Polymer, fine area": ("polymer_fine", "classes", "fire_stiffness", ["softer", "stiffer"], "FIRE (not EDS)")}
PLAN_FIELDS = {"Brass": "brass", "Polymer, fine": "polymer_fine", "Polymer, broad": "polymer_broad", "Wire, 20 µm": "wire20"}
SCORE_NAMES = {"bsd_slope": "BSD slope (fixed score)", "se_grad": "SE gradient (fixed score)"}


def load(stacks: Path, name: str) -> tuple[dict, dict]:
    return dict(np.load(stacks / f"{name}.npz")), json.loads((stacks / f"{name}.json").read_text())


def plan_table(ch: dict, meta: dict) -> dict[str, np.ndarray]:
    """Per-tile truth and scores of one field, as in recommend_measurements.py."""
    feats = fast_features(ch, meta["frame"], TILE)
    truth = recommend.tile_stat(ch["afm"], TILE, "roughness")
    primary = PRIMARY_RELIEF["bsd_slope" in feats]
    valid = np.isfinite(truth) & np.all([np.isfinite(f) for f in feats.values()], axis=0)
    return {"truth": truth[valid], SCORE_NAMES[primary]: feats[primary][valid], "highest SE variance": feats["se_std"][valid]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    cfg = config_module.load(args.config)
    stacks, phases = cfg.path("derived_root") / "stacks", cfg.path("derived_root") / "phases"
    args.out.mkdir(parents=True, exist_ok=True)
    made: dict[str, dict] = {}

    def save(fig, name: str, finding: str, shows: str) -> None:
        fig.savefig(args.out / name, dpi=args.dpi, facecolor="white", bbox_inches="tight", pad_inches=0.05)
        made[name] = {"finding": finding, "shows": shows}
        print("wrote", args.out / name, flush=True)

    for name, before in REGISTRATION_FIELDS.items():
        ch, meta = load(stacks, name)
        shift = tuple(int(round(s / BIN)) for s in meta["afm_shift_sem_px"])
        fig = figures.registration(ch["bsd_slope_abs"], ch["afm"], shift, meta["pixel_um"], before)
        save(fig, f"fig1_registration_{name}.png", "brass_slope_fit.py, register_fields.py", f"BSD slope magnitude; AFM slope magnitude at the {before} and after the shift {meta['afm_shift_sem_px']} SEM px")

    ch, meta = load(stacks, "brass")
    fig = figures.height_comparison(ch["bsd_height_saved"], ch["afm"], to_nm=1e3, pixel_um=meta["pixel_um"])
    save(fig, "fig2_bsd_height_vs_afm.png", "brass_height_check.py", "brass: saved BSD shape-from-shading height and AFM trace, plane removed, on the stack grid (numbers: brass_height_check.py, full SEM grid)")

    fields = {}
    for title, (name, key, channel, low_to_high, source) in CLASS_FIELDS.items():
        ch, _ = load(stacks, name)
        classes = dict(np.load(phases / f"{name}.npz"))[key]
        fields[title] = (ch["se"], classes, figures.names_by_rank(classes, ch[channel], low_to_high), source)
    save(figures.class_maps(fields), "fig3_class_maps.png", "classify_phases.py", "SE image and material classes, named by the mean of the channel they were made from")

    tables = {title: plan_table(*load(stacks, name)) for title, name in PLAN_FIELDS.items()}
    save(figures.capture_curves(tables), "fig4_measurement_plan.png", "recommend_measurements.py", f"capture curves, tiles of {TILE} stack pixels; vertical line: 20 % budget")

    meta = {"figures": made, "provenance": provenance.collect({"script": "scripts/make_figures.py", **cfg.as_dict()}, seed=cfg.seed)}
    (args.out / "figures.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
