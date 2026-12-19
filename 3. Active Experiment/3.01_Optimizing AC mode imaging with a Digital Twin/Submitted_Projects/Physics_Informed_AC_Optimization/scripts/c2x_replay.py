"""Offline replay (no twin): apply B's candidate rule to algorithm A's SAVED tuning lines.

B judges a candidate on its settled line (the line after the settings changed), needs all
256 readings repulsive and a margin >= 3 deg, and takes the lowest settled peak force.
A took max(first, second line) over its candidates and then lowered r by 0.05 and ramped
the gain.  This replay only re-ranks points A measured; it cannot show points A never
visited, and it says nothing about the final image.

  py -3.14 scripts/c2x_replay.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NN = 1e-9
OUT = ROOT / "results" / "c2x" / "offline"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted((ROOT / "results" / "bench").glob("c0*_c2.json")):
        d = json.loads(p.read_text(encoding="utf8"))
        T = d["tuning_lines"]
        settled = [b for a, b in zip(T, T[1:]) if all(abs(a[k] - b[k]) <= 1e-6 * abs(b[k]) + 1e-15 for k in ("A0", "r", "gain"))]
        ok = [s for s in settled if s["rep_frac"] == 1.0 and 90 - s["phase_max"] >= 3.0 and abs(s["gain"] - 15) < 1e-9]
        best = min(ok, key=lambda s: s["fmax"]) if ok else None
        a_best = min(d["choice"]["candidates"], key=lambda c: c["fmax"])
        rows.append(dict(cond=p.stem[:-3], A_candidate=dict(A0_nm=a_best["A0"] / 1e-9, r=a_best["r"], fmax_nN=a_best["fmax"] / NN),
                         A_final=dict(A0_nm=d["choice"]["A0"] / 1e-9, r=d["choice"]["r"], gain=d["choice"]["gain"],
                                      fmax_nN=d["score"]["fmax_nN"] if "score" in d else None),
                         B_rule=None if best is None else dict(A0_nm=best["A0"] / 1e-9, r=best["r"], fmax_nN=best["fmax"] / NN,
                                                               margin=90 - best["phase_max"]),
                         settled_lines=len(settled), qualifying=len(ok)))
    (OUT / "replay_selection.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    for r in rows:
        b = r["B_rule"]
        print(f"{r['cond']:15s} A candidate {r['A_candidate']['A0_nm']:5.1f} nm r {r['A_candidate']['r']:.2f} "
              f"{r['A_candidate']['fmax_nN']:6.1f} nN | A final r {r['A_final']['r']:.2f} g {r['A_final']['gain']:.1f} "
              f"{(r['A_final']['fmax_nN'] or 0):6.1f} nN | B rule on A's lines: "
              + ("none" if b is None else f"{b['A0_nm']:5.1f} nm r {b['r']:.2f} {b['fmax_nN']:6.1f} nN margin {b['margin']:.1f}")
              + f"  ({r['qualifying']}/{r['settled_lines']} settled lines qualify)")


if __name__ == "__main__":
    main()
