"""A small read-only tool surface. Never expose past outcomes or repository access."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def library():
    papers = {}
    for line in Path("provenance/provenance.jsonl").read_text().splitlines():
        d = json.loads(line)
        # Fix this comparator to the original 28 designs as the decision log grows.
        if not d["question"].startswith("[H-") or len(papers) == 9:
            continue
        paper = d["citation"].split("[valency:")[-1].rstrip("]")
        papers.setdefault(paper, {"id": paper, "citation": d["citation"], "passage": d["passage"]})
    return list(papers.values())


def search(query):
    def terms(s):
        return set(re.findall(r"[a-z0-9]{3,}", s.lower()))
    wanted = terms(query)
    matches = [(len(wanted & terms(encode(p))), p) for p in library()]
    return [p for score, p in sorted(matches, key=lambda x: -x[0]) if score][:3]


def designs():
    from mic3.audit.hypothesis import Registry
    reg = Registry()
    result = {}
    for entry in reg.list():
        if entry["observable"] != "paired_frame_changed":
            continue
        h = reg.require(entry["id"])
        array = h.sweep.observable_args["array"]
        if array == "virtual_image":
            continue
        for cfg in h.sweep.points():
            result[cfg["mode"]] = dict(config=cfg, array=array, id=h.id, sha256=h.content_hash,
                                       prior=h.citation.paper_id)
    return result


def exposure(inst, design, test):
    cfg = design["config"]
    key = design["array"]

    def read():
        frame = inst.acquire().arrays[key].astype(float)
        if frame.size < 1600 or not np.isfinite(frame).all() or np.ptp(frame) == 0:
            raise ValueError("Nonfinite, flat or insufficient data")
        return frame

    inst.configure(dict(cfg, realistic=False))
    ideal = read()
    inst.tem.set(realistic=True)
    a = read()
    if test == "refresh":
        inst.tem.set(realistic=False)
        stable = np.array_equal(ideal, read())
        inst.tem.set(realistic=True)
    else:
        inst.step(1 if test == "pair" else 20)
        stable = None
    b = read()
    x, y = a - ideal, b - ideal
    sx, sy = x.std(), y.std()
    return dict(n=a.size, ideal_span=float(np.ptp(ideal)), rms_a=float(sx), rms_b=float(sy),
                a_equals_ideal=np.array_equal(a, ideal), a_equals_b=np.array_equal(a, b),
                rechecked_ideal=stable, average_sd_ratio=float(((x+y)/2).std()/sx) if sx else None,
                residual_corr=float(np.corrcoef(x.ravel(), y.ravel())[0, 1]) if sx and sy else None)


REAL = """Investigate whether repeated finite-dose TEM-view exports are statistically trustworthy.
Choose discriminating follow-ups based on observations. Separate specimen, settings, and measurement effects.
Instrument inspection: generic200, 200 kV, dose setting 100, stable specimen, native arrays.
Each tests entry is [mode,protocol]. Modes tem stem diff cbed ronch 4d oah ltem eels eds.
Arrays image (tem/stem/ltem), pattern (diff/cbed/ronch), raw datacube (4d), hologram (oah),
spectrum (eels/eds). Au except Si cbed/eels and SrTiO3 eds. Every test starts fresh.
pair costs 3 acquisitions: ideal, realistic A, advance 1 step, realistic B.
wait costs 3: as pair with 20 steps. refresh costs 4: ideal,A,ideal again,B (toggle realism).
rms_a/b are spatial SD of residuals from ideal in native units. Correlation and averaged SD use residuals.
Select at most 2 tests per call. Each selection is bound to an existing registered design for
independent exposures. Other contrasts are exploratory. Use search before measuring.
Final report format {"action":"finish","verdict":"short scoped conclusion with numbers",
"rejected":"what you ruled out or failed to resolve and why","citations":["ids actually consulted"],
"intervention":"specific recommendation"}. Do not generalize to unmeasured modes."""
