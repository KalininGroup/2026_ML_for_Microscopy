"""Checks for the pi/4 element and the expert-comparison screen.

Criteria: results/app_core/app_gaps_criteria.json (written before this ran).

G1  re-run verify_core.py into results/app_core/g1_rerun/ and compare its CSV with the
    original, value by value; compare the SHA-256 of core.py.
UP  hand the app's upload button a real Streamlit UploadedFile (TEM 26, a TRAIN image)
    and run the app script headless. The operating system's file picker is NOT exercised.
G2  the CSV export: no corrected column, sep_nm is the uncorrected value of core.py.

Run: python app/verify_gaps.py
"""
import hashlib
import json
import sys
from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
sys.path[:0] = [str(APP), str(APP.parent)]

import app_logic as logic
import core
import verify_core as vc

SEED = 0
OUTDIR = vc.RES                       # results/app_core
RERUN = OUTDIR / "g1_rerun"
UPLOAD = logic.TEM_DIR / "Os80_IIb_26_Basallamina.nxs"


def log(msg):
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(OUTDIR / "verify_gaps.log", "a") as f:
        f.write(line + "\n")


def g1():
    original = OUTDIR / "verify_core.csv"
    before = original.read_bytes()
    RERUN.mkdir(exist_ok=True)
    vc.RES, vc.FIG = RERUN, RERUN / "12_app_core_rerun.png"
    argv, sys.argv = sys.argv, ["verify_core.py"]
    vc.main()
    sys.argv = argv
    assert original.read_bytes() == before, "the original CSV was touched"
    a = pd.read_csv(original, comment="#")
    b = pd.read_csv(RERUN / "verify_core.csv", comment="#")
    same_shape = list(a.columns) == list(b.columns) and len(a) == len(b)
    different = [c for c in a.columns if not same_shape or not a[c].equals(b[c])]
    wanted = json.loads((OUTDIR / "app_gaps_criteria.json").read_text())["core_py_sha256_before"]
    sha_same = hashlib.sha256((APP / "core.py").read_bytes()).hexdigest() == wanted
    return dict(passed=same_shape and not different and sha_same, core_py_unchanged=sha_same,
                rows=len(a), columns=len(a.columns), columns_that_differ=different,
                medians_nm={r.image: [float(r.median_sep_nm), float(s.median_sep_nm)]
                            for r, s in zip(a.itertuples(), b.itertuples())})


def upload_and_csv():
    import streamlit as st
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
    from streamlit.testing.v1 import AppTest

    record = UploadedFileRec("test", UPLOAD.name, "application/octet-stream", UPLOAD.read_bytes())
    uploaded = UploadedFile(record, None)
    real, st.file_uploader = st.file_uploader, lambda *a, **k: uploaded
    try:
        at = AppTest.from_file(str(APP / "app.py"), default_timeout=600).run()
        at.sidebar.radio[0].set_value("Another file").run()
        next(w for w in at.radio if w.label.startswith("Which line")).set_value("The doctor's line").run()
        assert not at.exception, at.exception
        head = at.subheader[0].value
        median = at.metric[0].value
        collapsed = [e.label for e in at.expander]
        headline = [m.label for m in at.metric]
    finally:
        st.file_uploader = real
    log(f"upload: {head}; median {median}; metrics {headline}; expanders {collapsed}")

    name, data = logic.read_upload(uploaded)
    img, px, note, mask, _ = logic.load_marked(name, data, None)
    lines = [np.round(x, 1).tolist() for x in logic.skeleton_lines(mask)]
    r = core.measure_lines(img, px, lines, logic.HALF_WIDTH_NM, logic.STEP_NM)
    text = logic.csv_text(r, name, note, "middle of the doctor's brush marking")
    table = pd.read_csv(StringIO(text), comment="#")
    u = r["used"]
    no_column = not [c for c in table.columns if "corr" in c.lower() or "pi" == c.lower()]
    uncorrected = np.allclose(table.sep_nm[table.used == 1], r["sep_nm"][u], atol=0.006)
    corrected = f"{float(core.oblique_correction(r['median_sep_nm'])):.2f}"
    return (dict(passed=median == f"{r['median_sep_nm']:.1f} nm", file=UPLOAD.name,
                 subheader=head, median_shown=median, os_file_picker_exercised=False),
            dict(passed=no_column and uncorrected and corrected not in text
                 and not any("π" in x for x in headline),
                 csv_columns=list(table.columns), sep_nm_is_uncorrected=bool(uncorrected),
                 headline_metrics=headline, expanders=collapsed))


def main():
    np.random.seed(SEED)
    log(f"start args={sys.argv[1:]} seed={SEED} core={core.VERSION} app={logic.APP_VERSION}")
    first = g1()
    log(f"G1 {first}")
    up, second = upload_and_csv()
    log(f"UPLOAD {up}")
    log(f"G2 {second}")
    out = OUTDIR / "app_gaps_results.json"
    out.write_text(json.dumps(dict(G1=first, upload_handler=up, G2=second), indent=1))
    log(f"end; outputs: {out}, {RERUN}/")


if __name__ == "__main__":
    main()
