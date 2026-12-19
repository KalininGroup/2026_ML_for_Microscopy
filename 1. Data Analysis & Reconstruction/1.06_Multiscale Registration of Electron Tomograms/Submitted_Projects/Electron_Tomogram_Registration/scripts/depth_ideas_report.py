"""Extra sections of the depth-bottleneck report (workflow depth-ideas.yml), beyond the variant table:

1. joint registration across reconstructions: where the joint fit puts each tomogram compared with
   the final IsoNet, raw and deconvolved placements (its own cross-reconstruction check is not
   independent, so it is judged by these distances and by its restart spread);
2. physics transfer fitted per tomogram (blur in-plane and along z, missing-wedge tilt);
3. multi-slab depth at the evidence winner vs the final box;
4. what the Medium/High/Low archives hold besides the tomograms (tilt series, alignments).

    python scripts/depth_ideas_report.py --out results/depth_ideas/extra.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from hackathon_alignment.align import corner_distance

HIGH_SHAPE = (68, 552, 552)
NM = 4.0
CENTRE = np.array([33.5, 275.5, 275.5, 1.0])


def ts(name: str) -> str:
    m = re.search(r"ts_(\d+)", name)
    return m.group(1) if m else name


def load(path: str | Path) -> dict:
    f = Path(path) / "results.json"
    return {ts(k): v for k, v in json.loads(f.read_text()).items()} if f.exists() else {}


def zc(r: dict) -> float:
    return float((np.asarray(r["matrix"]) @ CENTRE)[0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--root", default="results/depth_ideas")
    a = p.parse_args()
    root = Path(a.root)
    final = {s: load(f"results/joint_final_{s}") for s in ("isonet", "raw", "deconv")}
    L = ["## Joint registration across reconstructions (IsoNet + raw + deconvolved scored together)", ""]
    jr = load(root / "jointrec_isonet")
    if jr:
        rows = []
        for k, r in sorted(jr.items()):
            M = np.asarray(r["matrix"])
            row = {"ts": k, "label": r["reliability"], "final label": final["isonet"][k]["reliability"],
                   "restart spread nm": r["stability_median_nm"]}
            for s in ("isonet", "raw", "deconv"):
                row[f"to final {s} nm"] = NM * corner_distance(M, np.asarray(final[s][k]["matrix"]), HIGH_SHAPE)
            row["depth change vs final IsoNet nm"] = NM * (zc(r) - zc(final["isonet"][k]))
            rows.append(row)
        df = pd.DataFrame(rows).set_index("ts")
        L += ["```", df.round(1).to_string(), "```", "",
              "labels " + "/".join(str(int((df["label"] == x).sum())) for x in ("reliable", "uncertain", "unreliable")),
              "(rel/unc/unrel). A joint fit agrees with itself across reconstructions by construction, so the "
              "cross-reconstruction rule cannot be applied; it is a candidate only if it stays within 4 nm of the "
              "final placement for every reliable tomogram and lowers the restart spread of the uncertain ones.", ""]
    else:
        L += ["_missing_", ""]

    L += ["## Physics transfer fitted per tomogram (IsoNet run)", ""]
    ph = load(root / "physics_isonet")
    if ph:
        rows = [{"ts": k, "blur xy vox": r["extra"]["spectral_match"]["sxy"], "blur z vox": r["extra"]["spectral_match"]["sz"],
                 "wedge tilt deg": r["extra"]["spectral_match"]["tilt"], "fit cost": r["extra"]["spectral_match"]["cost"]}
                for k, r in sorted(ph.items()) if r["extra"].get("spectral_match")]
        L += ["```", pd.DataFrame(rows).set_index("ts").round(2).to_string(), "```", ""]
    else:
        L += ["_missing_", ""]

    L += ["## Multi-slab depth at the evidence winner (IsoNet run)", ""]
    sl = load(root / "slab_isonet")
    if sl:
        rows = []
        for k, r in sorted(sl.items()):
            si = r["extra"].get("slab") or {}
            top = zc(final["isonet"][k]) - 33.5 * 0.275 * final["isonet"][k]["relative_scale"]
            rows.append({"ts": k, "slab start depth (vox)": si.get("best_z0_at_winner"),
                         "final box top (vox)": top, "label": r["reliability"]})
        L += ["```", pd.DataFrame(rows).set_index("ts").round(1).to_string(), "```", ""]
    else:
        L += ["_missing_", ""]

    L += ["## What the archives hold besides tomograms", ""]
    for f in sorted(Path("listing").glob("*.txt")) if Path("listing").exists() else []:
        names = [ln.split("\t") for ln in f.read_text().splitlines() if "\t" in ln]
        ext = Counter(Path(n).suffix.lower() or "(none)" for n, _ in names)
        tilt = [n for n, _ in names if re.search(r"\.(st|tlt|xf|mdoc|ali|rawtlt|xtilt|tomostar|xml)$|tiltstack|tilt_series|tiltseries/[^/]*\.mrc$", n, re.I)]
        gb = sum(int(s) for _, s in names) / 1e9
        L += [f"### {f.stem}: {len(names)} files, {gb:.1f} GB", "", "by extension: " +
              ", ".join(f"{e} {n}" for e, n in ext.most_common(12)), "",
              f"tilt-series related ({len(tilt)}):", "", "```", *tilt[:60], "```", ""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
