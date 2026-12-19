"""The users' adoption rule (2026-12-15 night): does the retrained alarm replace the stored one as "our best"?

    F:/Anaconda/envs/microhack/python.exe results/track_a/d5_adoption.py [RUN_FOLDER]

Reads what the night job wrote (d2/verdict1.json, final.json, scores_final_*.npz, lists/mix_final_*); scores nothing anew and
writes d5_adoption.md and d5_adoption.png beside them. Fresh scans: `mix_final`, used for no fit, choice or level.
Stored alarm at 0.886 (our best until now), new alarm at its pooled level. Per recorder, on the same scans:
  missed    new alarm misses more damaged scans, exact sign test on the scans where the two differ, p < 0.05 -> fails
  delay     mean cost (missed or premature = all remaining lines), 95 % bootstrap interval of the difference wholly > 0 -> fails
  clean     false alarms on track B's loop below 10 % and lower than the stored alarm's (sign test p < 0.05)
Adopted only if all hold for the official simulator and for the loop. Written before any result of the night job existed.
Two more tables keep detector and level apart: stored alarm at its own pooled level against the new alarm at its pooled
level (the detector alone), and stored at 0.886 against stored at its pooled level (the level alone). Both pooled levels aim
at the same 5 %, so a better detector may show as fewer misses or less delay instead of fewer false alarms. If it is
better in none of them, the honest result is "stored alarm with a level from mixed scans".
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import d2_mixed as d2  # first: sets the DLL folder

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from copilot.control.false_alarms import sign_p, wilson

STORED_TAU = 0.886
NAMES = {"official": "organisers' simulator", "official_wide": "organisers', other noise", "loop": "track B's loop",
         "loop_conf": "loop + organisers' disturbances"}


def outcomes(p: np.ndarray, onset: np.ndarray, damaged: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """alarm (any), missed (damaged without alarm), cost in lines (damaged only, otherwise nan)."""
    hit = np.where(p[:, -1] >= tau, np.argmax(p >= tau, axis=1), -1)
    cost = np.where(hit >= onset, hit - onset, p.shape[1] - onset).astype(float)
    return hit >= 0, damaged & (hit < 0), np.where(damaged, cost, np.nan)


def compare(a: tuple, b: tuple, labels: list[dict]) -> tuple[list[str], dict, list]:
    """Table, rule checks and figure rows of alarm b against alarm a, each (name, p curves, level), on the same scans."""
    onset, cls = (np.array([lab[k] for lab in labels]) for k in ("onset_line", "degradation_class"))
    rec, d = np.array([lab["recorder"] for lab in labels]), cls > 0
    (A0, M0, C0), (A1, M1, C1) = (outcomes(p, onset, d, tau) for _, p, tau in (a, b))
    rng, ok, fig_rows = np.random.default_rng(0), {}, []
    pct = lambda k, n: f"{100 * k / n:.1f} % [{100 * wilson(k, n)[0]:.1f}, {100 * wilson(k, n)[1]:.1f}]"
    out = ["", f"**{a[0]} at {a[2]:.4f} (first) against {b[0]} at {b[2]:.4f} (second)**", "",
           "| Scans from | false alarms first | false alarms second | p | missed first | missed second | p | mean delay cost first -> second, difference |",
           "|---|---|---|---|---|---|---|---|"]
    for r in d2.RECORDERS:
        c, g = (rec == r) & ~d, (rec == r) & d
        new, old = int((A1 & ~A0 & c).sum()), int((A0 & ~A1 & c).sum())
        mn, mo = int((M1 & ~M0 & g).sum()), int((M0 & ~M1 & g).sum())
        diff = (C1 - C0)[g]
        lo, hi = np.percentile([rng.choice(diff, diff.size).mean() for _ in range(2000)], (2.5, 97.5))
        far0, far1, m0, m1 = int(A0[c].sum()), int(A1[c].sum()), int(M0[g].sum()), int(M1[g].sum())
        fewer = new < old and sign_p(new, old) < 0.05
        ok[r] = {"missed": not (mn > mo and sign_p(mn, mo) < 0.05), "delay": not lo > 0,
                 "false alarms": far1 < 0.1 * c.sum() and fewer}
        ok[r]["better"] = [k for k, v in (("false alarms", fewer), ("misses", mn < mo and sign_p(mn, mo) < 0.05), ("delay", hi < 0)) if v]
        ok[r]["worse"] = [k for k, v in (("false alarms", new > old and sign_p(new, old) < 0.05), ("misses", not ok[r]["missed"]),
                                         ("delay", not ok[r]["delay"])) if v]
        fig_rows.append((r, far0, far1, int(c.sum()), m0, m1, int(g.sum())))
        out.append(f"| {NAMES[r]} | {pct(far0, c.sum())} | {pct(far1, c.sum())} | {sign_p(new, old):.3f} | {pct(m0, g.sum())} | "
                   f"{pct(m1, g.sum())} | {sign_p(mn, mo):.3f} | {C0[g].mean():.0f} -> {C1[g].mean():.0f}, {diff.mean():+.0f} [{lo:+.0f}, {hi:+.0f}] |")
    return out, ok, fig_rows


def main() -> None:
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else d2.OUT
    if "smoke" in run.name:
        d2.use_smoke()
    winner = json.loads((run / "choice.json").read_text(encoding="utf-8"))["chosen"]
    models = json.loads((run / "final.json").read_text(encoding="utf-8"))["models"]
    name = d2.LISTS["final"]
    _, labels = d2.load_set(name)
    curves = lambda m: np.load(run / f"scores_final_{m}.npz")[f"{name}_p"]
    P = curves("v1")
    stored, own = ("stored alarm", P, STORED_TAU), ("stored alarm", P, models["v1"]["taus"]["pooled"])
    level_table = compare(stored, own, labels)[0]
    head = [f"{len(labels)} fresh scans, 95 % intervals, p: sign test on the same scans."]
    if winner == "v1":
        text = "\n".join(["No candidate met the selection rule of the night job; the stored alarm stays.", "", *head,
                          "", "The level alone:", *level_table])
        (run / "d5_adoption.md").write_text(text + "\n", encoding="utf-8")
        print(text)
        return
    new = (f"new alarm (model {winner})", curves(winner), models[winner]["taus"]["pooled"])
    table, ok, fig_rows = compare(stored, new, labels)
    detector_table, alone, _ = compare(own, new, labels)
    out = [*head, *table]
    need = {f"{k}, {NAMES[r]}": ok[r][k] for r in ("official", "loop") for k in (("missed", "delay") if r == "official" else ("missed", "delay", "false alarms"))}
    out += ["", "Rule: " + "; ".join(f"{k}: {'holds' if v else 'FAILS'}" for k, v in need.items()) + ".",
            f"**{'Adopted as our best' if all(need.values()) else 'Not adopted, the stored alarm stays'}** (users' rule of 2026-12-15).",
            "The night job chose the candidate by another rule: lowest mean delay cost on mixed scans, at most 5 % more on official "
            "scans. The loop scans here vary noise and speed; track B's own repeat uses its standard settings."]
    out += ["", "The detector alone, both at the pooled level set by the same rule:", *detector_table, "",
            "Detector alone, beyond chance: " + "; ".join(
                f"{NAMES[r]}: better in {', '.join(alone[r]['better']) or 'nothing'}, worse in {', '.join(alone[r]['worse']) or 'nothing'}"
                for r in d2.RECORDERS) + ".",
            "Better in nothing on the loop means: the gain is the level, not a new alarm.", "", "The level alone:", *level_table]
    (run / "d5_adoption.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    y = np.arange(len(fig_rows))
    for ax, (i, n, title) in zip(axes, ((1, 3, "False alarms on undamaged scans (%)"), (4, 6, "Missed damaged scans (%)"))):
        for off, j, color, text in ((-0.12, i, "#6b7280", "stored"), (0.12, i + 1, "#1d6fb8", "new")):
            v = np.array([100 * row[j] / row[n] for row in fig_rows])
            ci = 100 * np.array([wilson(row[j], row[n]) for row in fig_rows]).T
            ax.errorbar(v, y + off, xerr=np.abs(ci - v), fmt="o", color=color, label=text, capsize=3)
        ax.set(title=title, yticks=y, yticklabels=[NAMES[row[0]] for row in fig_rows], xlim=(0, None))
        ax.grid(axis="x", alpha=0.3)
    axes[0].axvline(5, color="k", lw=0.8, ls=":")
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    fig.savefig(run / "d5_adoption.png", dpi=160)


if __name__ == "__main__":
    main()
