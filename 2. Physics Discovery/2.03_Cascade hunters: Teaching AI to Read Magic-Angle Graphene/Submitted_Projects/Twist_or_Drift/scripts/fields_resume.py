"""Sensitivity runs of the SHAPE study with fit-level checkpoints (for a loaded machine with short job limits).

    python scripts/fields_resume.py --cache DIR --sens NAME[,NAME...]
    python scripts/fields_resume.py --cache DIR --selftest

Identical computation to `fields_run.py --sens`: the stamped `fit_map` is wrapped so that every finished fit is stored
in DIR under a hash of all its inputs (source rows, fillings, targets, target spectra, family, metric, grid). A job
that is interrupted resumes from the stored fits; a stored fit is returned unchanged, so results do not depend on how
often the job was restarted.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import fields_common as fc
import fields_run as fr


def memoised(fit, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)

    def fit_map(src, targets, Qwin, family="warp+shift", metric="tv"):
        h = hashlib.sha256()
        for arr in (src.rows, src.nu, np.asarray(targets, float), Qwin):
            h.update(np.ascontiguousarray(arr).tobytes())
        h.update(json.dumps([family, metric, src.grid.half, src.grid.kmax, src.grid.pad, fc.MAX_GAP]).encode())
        f = cache / (h.hexdigest()[:32] + ".json")
        if f.exists():
            return json.loads(f.read_text())
        m = fit(src, targets, Qwin, family, metric)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(m))
        tmp.replace(f)
        return m

    return fit_map


def main():
    p = fc.parser(__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--sens", default="")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    fc.fit_map = memoised(fc.fit_map, a.cache)
    if a.selftest:                                                  # the known-answer controls (LMF runs only)
        import sys
        import fields_selftest
        sys.argv = [sys.argv[0], "--runs", a.runs] + (["--data", a.data] if a.data else [])
        fields_selftest.main()
    assert (fc.OUT / "prereg_stamp.json").exists()
    for name in [n for n in a.sens.split(",") if n]:
        res = fr.run_config(name, a)
        del res["rows"]
        fc.dump(res, fc.OUT / "sens" / f"{name}.json")
        fr.show(res)


if __name__ == "__main__":
    main()
