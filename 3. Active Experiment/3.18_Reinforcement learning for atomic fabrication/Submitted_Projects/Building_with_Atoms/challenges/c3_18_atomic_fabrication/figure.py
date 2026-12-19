"""Figure of the README from the saved report (nothing is trained): one build of the star and how every controller ends its 200 attempts. python figure.py -> result.png"""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from atomfab_gym.environments.lattice import Lattice
from submit import DESIGN
HERE = pathlib.Path(__file__).resolve().parent; R = json.loads((HERE.parents[1] / "outputs/3.18/fabrication/report.json").read_text()); L = Lattice(DESIGN.nx, DESIGN.ny); pos = np.array(L.positions)[:, :2]; SOFT = "#666666"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5}); fig = plt.figure(figsize=(13.5, 7), layout="constrained"); up, lo = fig.subfigures(2, 1, height_ratios=(1, 1.15))
run = next(r for r in R["runs"]["policy"] if r["metrics"]["exact_completion"] and 5 <= len(r["frames"]) <= 6); F = run["frames"]; ax = up.subplots(1, len(F))
for k, (a, f) in enumerate(zip(ax, F)):
    h = [a.scatter(*pos.T, s=45, color="#c2c2c2"), a.scatter(*pos[list(DESIGN.sensitive)].T, s=60, color="#ec4647", marker="x", lw=2), a.scatter(*pos[list(DESIGN.protected)].T, s=170, fc="none", ec="#191919", marker="s", lw=1.3), a.scatter(*pos[list(DESIGN.target)].T, s=230, fc="none", ec="#f2a600", lw=2.5), a.scatter(*pos[f["sites"]].T, s=95, color="#257de0")]
    if f["event"] != "initial": a.annotate("", pos[f["landing"]], pos[f["origin"]], arrowprops=dict(arrowstyle="->", color="#191919", lw=1.6))
    a.set_title("start" if k == 0 else f"shot {k}: {f['event']}\n{f['step_exposure']} exposure unit(s)"); a.set_aspect("equal"); a.axis("off")
up.legend(h, ("carbon", "sensitive carbon", "protected site", "target site", "silicon"), loc="outside lower center", ncol=5, frameon=False); up.suptitle("One build by our agent (arrow: the last exchange)", fontsize=13)
a = lo.subplots(); N = dict(best_possible="Best possible (knows the beam)", policy="Ours, training 1", ours_seed_29="Ours, training 2", ours_seed_41="Ours, training 3", planner="Kit's planner (knows the beam)", dose_aware="Kit's dose-aware (knows the beam)", greedy="Kit's greedy", kit_q_learner="Kit's Q learner"); n = 200
for i, (k, t) in enumerate(N.items()):
    v = R["summaries"][k]; e, d = v["completion_rate"], v["damage_rate"]; x = 0
    for w, c in ((e, "#257de0"), (d, "#f47230"), (1 - e - d, "#c2c2c2")): a.barh(i, w, left=x, color=c, height=.62, edgecolor="white", lw=2); x += w
    z = 1.96; c0 = (e + z * z / 2 / n) / (1 + z * z / n); hw = z * np.sqrt(e * (1 - e) / n + z * z / 4 / n / n) / (1 + z * z / n); a.plot([c0 - hw, c0 + hw], [i, i], color="#191919", lw=1.8); a.text(.012 if e > .1 else .022, i, f"{e:.1%}", va="center", color="white" if e > .1 else "#191919", bbox=None if e > .1 else dict(fc="white", ec="none", pad=1))
a.set_yticks(range(len(N)), N.values()); a.invert_yaxis(); a.set_xlim(0, 1); a.set_xticks(np.arange(0, 1.01, .2), [f"{q:.0%}" for q in np.arange(0, 1.01, .2)]); a.set_xlabel("share of 200 attempts", color=SOFT); a.set_title("How the attempts end (black line: 95 % interval of the exact builds)"); a.spines[["top", "right", "left"]].set_visible(False); a.tick_params(length=0)
a.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#257de0", "#f47230", "#c2c2c2")], ("exact build", "ended by damage", "budget used up"), loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, frameon=False)
fig.savefig(HERE / "result.png", dpi=100)
