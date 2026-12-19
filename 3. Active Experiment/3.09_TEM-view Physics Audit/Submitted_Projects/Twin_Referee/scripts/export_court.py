"""Builds docs/court/data.js, everything the Referee Court page shows, from the logs in evidence/.

    python scripts/export_court.py

The page ships recorded results only: no TEM-view code, no API key, no server. For every hash-chained log it also
ships each row's preimage (the exact text that was hashed), so a browser can recompute every fingerprint.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twin_referee.laws import LAWS  # noqa: E402

EV = ROOT / "evidence"
OUT = ROOT / "docs" / "court"

FIX_OF = {"heating": "01-atoms-keep-their-weight", "composition_zoom": "01-atoms-keep-their-weight",
          "shot_noise": "02-scripts-get-shot-noise", "damage_any_mode": "03-damage-in-every-mode",
          "probe_blur": "04-energy-spread-blurs-the-probe", "haadf_thickness": "05-dark-field-on-one-scale",
          "damage_voltage": "06-damage-follows-the-cross-section"}
FINDING_OF = {"heating": "01-atoms-gain-weight", "composition_zoom": "01-atoms-gain-weight", "shot_noise": "02-no-shot-noise",
              "damage_any_mode": "03-damage-stops", "probe_blur": "04-probe-stays-sharp", "haadf_thickness": "05-thickness-vanishes",
              "damage_voltage": "06-damage-too-steep"}


def preimage(row):
    return json.dumps({k: v for k, v in row.items() if k != "hash"}, sort_keys=True)


def chain(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return [dict(row=r, pre=preimage(r)) for r in rows]


def laws():
    bond = json.loads((EV / "valency" / "bond_check.json").read_text())
    by_law = {}
    for r in bond["rows"]:
        for law in r["laws"]:
            by_law.setdefault(law, []).append(dict(reference=r["reference"], id=r["cited_id"], found=r["found"],
                                                   title=(r.get("paper") or {}).get("title"), rank=r.get("rank_in_search"),
                                                   query=r["query"], request_ids=r["request_ids"],
                                                   related=[x["title"] for x in r.get("related", [])][:3]))
    out = []
    for k, law in LAWS.items():
        out.append(dict(id=k, statement=law.statement, quantity=law.quantity, band=list(law.band), why_band=law.why_band,
                        cites=[dict(text=c["text"], url=c.get("url")) for c in law.cites], valency=by_law.get(k, []),
                        fix=FIX_OF.get(k), finding=FINDING_OF.get(k),
                        scope={a: (list(b) if isinstance(b, (list, tuple)) else b) for a, b in law.scope.items()}))
    return out, dict(checked=bond["checked"], calls=bond["calls"], sources=bond["sources"], resolve=bond["resolve"],
                     found_again=bond["found_again_by_stored_search"], log_intact=bond["log_intact"])


def patches():
    return {p.stem: p.read_text() for p in sorted((ROOT / "fixes").glob("*.patch"))}


def repeats():
    out = {}
    for twin in ("original", "repaired"):
        rows = json.loads((EV / "repeats" / f"{twin}_summary.json").read_text())
        counts = {}
        for r in rows:
            for law, v in r.items():
                counts.setdefault(law, {}).setdefault(v, 0)
                counts[law][v] += 1
        out[twin] = dict(n=len(rows), counts=counts)
    return out


def faults():
    sys.path.insert(0, str(ROOT))
    from twin_referee.faults import FAULTS
    rows = []
    for fid, f in FAULTS.items():
        p = EV / "faults" / f"{fid}.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())["summary"]
        should = list(f.should_break)
        accused = [k for k, v in s.items() if v == "BROKEN"]
        once = [k for k, v in s.items() if v == "broken once"]
        outcome = ("named" if should and set(should) <= set(accused) else "broken once" if should and set(should) & set(once)
                   else "not seen" if not accused else "wrong")
        if accused and not set(accused) <= set(should):
            outcome = "wrong"
        rows.append(dict(id=fid, what=getattr(f, "what", ""), should_break=should, accused=accused, once=once, outcome=outcome))
    return rows


def sessions():
    out = []
    res = {r["round"]: r for r in json.loads((EV / "sealed" / "results.json").read_text())}
    fps = json.loads((EV / "sealed" / "fingerprints.json").read_text())
    for i in range(1, 9):
        name = f"round{i}"
        r = res[name]
        out.append(dict(id=name, title=f"Sealed round {i}", kind="sealed", rows=chain(EV / "sealed" / f"{name}.jsonl"),
                        sealed=dict(fingerprint=fps[name], answer=r["answer"], answer_pre=json.dumps(r["answer"], sort_keys=True),
                                    what=r["what"], should_break=r["should_break"], accused=r["accused"], right=r["right"])))
    out.append(dict(id="open", title="Open session on TEM-view as supplied", kind="open", rows=chain(EV / "agent_session_original.jsonl")))
    for twin, title in (("original", "Standard audit: TEM-view as supplied"), ("repaired", "Standard audit: the repaired twin")):
        out.append(dict(id=f"audit-{twin}", title=title, kind="audit", rows=chain(EV / "audits" / f"{twin}.jsonl")))
    return out, fps


def m1():
    tables = json.loads((EV / "m1" / "dose_tables.json").read_text())
    res = json.loads((EV / "m1" / "results.json").read_text())
    runs = []
    for r in res["runs"]:
        tr = EV / "m1" / "runs" / f"{r['arm']}_{r['run']}.json"
        prompt = json.loads(tr.read_text())["transcript"][0]["content"][0]["text"] if tr.exists() else ""
        runs.append(dict(arm=r["arm"], run=r["run"], model=r["model"], dose=r["submitted_dose"], reason=r["reason"],
                         tests=r["tests"], truth=r["truth_successes"], success=r["success"], prompt=prompt))
    order = {"unguarded": 0, "repaired": 1, "guarded": 2}
    runs.sort(key=lambda r: (order.get(r["arm"], 9), r["run"]))
    return dict(doses=tables["doses"], twins=tables["twins"], scorer=tables["scorer"], policy=tables["policy"],
                table={t: {d: v["n_success"] for d, v in tab.items()} for t, tab in tables["table"].items()},
                summary=res["summary"], runs=runs)


def what_the_agent_saw():
    """Small PNGs of the autofocus image at the lowest and a working dose, as supplied and with noise."""
    p = EV / "m1" / "what_the_agent_saw.npz"
    if not p.exists():
        return {}
    import base64
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(p)
    out = {}
    for k in z.files:
        a = np.asarray(z[k], float)
        if a.ndim != 2:
            continue
        lo, hi = np.percentile(a, [1, 99])
        buf = io.BytesIO()
        plt.imsave(buf, np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1), cmap="gray", format="png")
        out[k] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return out


def m1_models():
    out = []
    for f in sorted((EV / "m1" / "models").glob("*/results.json")):
        r = json.loads(f.read_text())
        out.append(dict(model=r.get("model", f.parent.name), summary=r["summary"],
                        runs=[dict(arm=x["arm"], run=x["run"], dose=x["submitted_dose"], success=x["success"], reason=x.get("reason", "")) for x in r["runs"]]))
    return out


def m2_models():
    f = EV / "m2" / "models" / "summary.json"
    return json.loads(f.read_text())["models"] if f.exists() else []


def m2():
    r = json.loads((EV / "m2" / "run2" / "results.json").read_text())
    pairs = {}
    for c in r["calls"]:
        for law, v in c["code"].items():
            jv = (c["judge"].get(law) or "missing").lower()
            key = f"{v.lower()} -> {jv}"
            pairs[key] = pairs.get(key, 0) + 1
    return dict(model=r["model"], summary=r["summary"], pairs=pairs, calls=len(r["calls"]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L, bond = laws()
    S, fps = sessions()
    audits = {t: json.loads((EV / "audits" / f"{t}.json").read_text())["summary"] for t in ("original", "repaired")}
    data = dict(laws=L, bond=bond, patches=patches(), repeats=repeats(), faults=faults(), sessions=S, audits=audits,
                m1=m1(), m2=m2(), m1_models=m1_models(), m2_models=m2_models(), saw=what_the_agent_saw(),
                claims=json.loads((EV / "claims.json").read_text()) if (EV / "claims.json").exists() else None)
    js = "window.COURT = " + json.dumps(data, separators=(",", ":")) + ";\n"
    (OUT / "data.js").write_text(js)
    print(f"wrote {OUT / 'data.js'} ({len(js) / 1e3:.0f} kB): {len(L)} laws, {len(S)} sessions, {len(data['faults'])} planted faults")


if __name__ == "__main__":
    main()
