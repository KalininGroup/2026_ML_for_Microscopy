"""Export afmflow results onto the EDS grid so EDS notebook 04/05 can use measured AFM height.

Run AFTER run_afm.py and AFTER EDS notebooks 01-03B, BEFORE notebook 04:
    python src/export_afm_to_eds.py \
        --afm-field AFM_test/afm_out_pipeline/brass \
        --eds-03b  <eds_root>/results/Brass_registration_03B/multimodal_features_03B.npz \
        --team-dir <eds_root>/results/Brass_team_inputs
Options: --unit-scale 1.0   (EDS stage units -> um)   --apply-check-offset   --min-coverage 0.8
"""
import argparse
import math
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from afmflow.eds_bridge import export_for_eds


def _summary_row(field_dir):
    f = Path(field_dir).parent / "summary_all_fields.csv"
    if not f.exists():
        return {}
    with open(f, newline="", encoding="utf-8") as fh:
        return next((r for r in csv.DictReader(fh) if r["field"] == Path(field_dir).name), {})


def _top_feature(field_dir):
    f = Path(field_dir) / "decision_table.csv"
    if not f.exists():
        return None
    with open(f, newline="", encoding="utf-8") as fh:
        r = next(csv.DictReader(fh), None)
    return (float(r["x_sem_um"]), float(r["y_sem_um"])) if r else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--afm-field", required=True, help="afmflow output folder of one field, e.g. .../afm_out_pipeline/brass")
    ap.add_argument("--eds-03b", required=True, help="multimodal_features_03B.npz (or 03's multimodal_features.npz)")
    ap.add_argument("--team-dir", required=True, help="where notebook 04 looks: <eds_root>/results/Brass_team_inputs")
    ap.add_argument("--unit-scale", type=float, default=1.0, help="EDS stage coordinate -> um factor")
    ap.add_argument("--min-coverage", type=float, default=0.8)
    ap.add_argument("--apply-check-offset", action="store_true",
                    help="apply the registration-check consensus offset (summary check_offset_um) to the AFM")
    ap.add_argument("--hypothesis-offset-um", nargs=2, type=float, metavar=("DX", "DY"))
    a = ap.parse_args()
    if a.apply_check_offset and a.hypothesis_offset_um is not None:
        ap.error("Choose either consensus offset or explicit hypothesis, not both.")

    row = _summary_row(a.afm_field)
    offset = (0.0, 0.0)
    mode = "saved_registration"

    if a.apply_check_offset or a.hypothesis_offset_um is not None:
        reg = json.loads((Path(a.afm_field) / "exports/registration.json").read_text())
        if reg.get("final") != "registration":
            ap.error("Offset requires an unchanged saved registration.")

    if a.hypothesis_offset_um is not None:
        offset = tuple(a.hypothesis_offset_um)
        if not all(math.isfinite(v) for v in offset):
            ap.error("Offset must be finite.")
        mode = "explicit_unvalidated_hypothesis"

    if a.apply_check_offset:
        if row.get("registration_flag") != "OFFSET":
            ap.error("No eligible consensus offset.")
        mode = "consensus_offset_preview"
        txt = (row.get("check_offset_um") or "").split("(")[0]
        if not txt.strip():
            sys.exit("no check_offset_um in summary_all_fields.csv for this field")
        offset = tuple(float(v) for v in txt.split(",")[:2])

    rep = export_for_eds(a.afm_field, a.eds_03b, a.team_dir, unit_scale=a.unit_scale, afm_offset_um=offset,
                         min_coverage=a.min_coverage, summary_row=row, check_point_um=_top_feature(a.afm_field))
    rep.update(
        offset_mode=mode,
        registration_validated=False,
        source_registration_flag=row.get("registration_flag"),
        registration_policy=row.get("registration_policy")
    )
    (Path(a.team_dir) / "afm_on_eds_grid.json").write_text(
        json.dumps(rep, indent=2, allow_nan=False)
    )
    print(json.dumps(rep, indent=2))
    cp = rep.get("check_point")
    if cp and cp["distance_um"] > 2.0:
        print(f"WARNING: top AFM feature is {cp['distance_um']:.1f} um from the nearest EDS cell centre - "
              "check units/orientation before trusting notebook 04.")
    print("OK: now run EDS notebook 04; expect 'AFM evidence: ... covered cells: N' with N > 0.")
