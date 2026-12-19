# %% [markdown]
# # 3.18 An agent that learns the beam, then plans
# An electron beam moves silicon atoms through graphene, one exchange with a neighbouring carbon at a time. The agent does not know how often an exposure works, strays or
# does damage. It counts what it sees (18 probabilities, the same everywhere), and plans the whole build with them.
# Target of our own choice: a star of four silicon atoms. The three arms wall off the centre, so the order of the moves matters.
# %%
import json, pathlib, numpy as np, matplotlib.pyplot as plt
from atomfab_gym.environments.lattice import Lattice
from exact import published
from learner import draw
from submit import DESIGN, LIMITS
D = pathlib.Path("../../outputs/3.18/fabrication"); R = json.loads((D / "report.json").read_text()); L = Lattice(DESIGN.nx, DESIGN.ny)
print("target sites", DESIGN.target, "| protected", DESIGN.protected, "| sensitive", DESIGN.sensitive, "|", R["declaration"]["episodes"], "paired attempts, simulator:", R["simulator"])
# %% [markdown]
# ## What the agent learned about the beam
# 1536 beam commands in the molecular dynamics environment. Rows: exposure of 1, 2, 3 units. Columns: exchange, stray, damage.
# %%
c = np.array(json.loads((D / "agent.json").read_text())["counts"]); P, Q = draw(c), published(LIMITS)
for k, s in enumerate(("ordinary sites", "sensitive sites")):
    print(s, "| commands seen:", c[k].sum(1).astype(int)); [print(f"   {l+1} unit(s): learned {np.round(P[k, l], 3)}   true {np.round(Q[k, l], 3)}") for l in range(3)]
# %% [markdown]
# ## One build, and one failure
# Blue: silicon. Rings: target sites. Crosses: sensitive sites, where the beam does more damage. Square: protected site.
# %%
pos = np.array(L.positions)[:, :2] if hasattr(L, "positions") else None
def frame(a, f):
    s = f["sites"]; a.scatter(*pos.T, s=45, color="#c8c8c8"); a.scatter(*pos[list(DESIGN.target)].T, s=190, fc="none", ec="#f2a600", lw=2); a.scatter(*pos[list(DESIGN.sensitive)].T, s=45, color="#ec4647", marker="x"); a.scatter(*pos[list(DESIGN.protected)].T, s=110, fc="none", ec="#666666", marker="s")
    a.scatter(*pos[s].T, s=85, color="#257de0"); a.set_title(f"{f['event']}, exposure {f['exposure']}", fontsize=9); a.axis("equal"); a.axis("off")
runs = R["runs"]["policy"]; good = next(r for r in runs if r["metrics"]["exact_completion"]); bad = next(r for r in runs if not r["metrics"]["exact_completion"])
for r, name in ((good, "complete"), (bad, "failed: " + str(bad["metrics"]["termination"]))):
    F = r["frames"][:8]; fig, ax = plt.subplots(1, len(F), figsize=(2.3 * len(F), 2.6), squeeze=False); [frame(a, f) for a, f in zip(ax[0], F)]; fig.suptitle(name, fontsize=11); plt.tight_layout(); plt.show()
# %% [markdown]
# ## Against the other controllers, same 200 starts
# %%
row = "{:28s}{:>9s}{:>10s}{:>9s}{:>10s}{:>9s}".format; print(row("", "exact", "accuracy", "damage", "exposure", "actions"))
N = dict(best_possible="best possible", policy="ours, training 17", ours_seed_29="ours, training 29", ours_seed_41="ours, training 41", planner="kit's planner (knows beam)", dose_aware="kit's dose-aware", greedy="kit's greedy", kit_q_learner="kit's Q learner", random="random")
for k, n in N.items(): v = R["summaries"][k]; print(row(n, f"{v['completion_rate']:.3f}", f"{v['accuracy_pct']['mean']:.1f}", f"{v['damage_rate']:.3f}", f"{v['exposure']['mean']:.1f}", f"{v['actions']['mean']:.1f}"))
# %% [markdown]
# With 200 attempts the uncertainty is about 0.03: ours, the best possible and the kit's planner are not clearly separated.
# ## Which reward function? (`rewards.py`, the kit's bent trimer, five trainings each, 2000 attempts)
# %%
W = json.load(open("../../outputs/3.18/rewards.json")); names = list(dict.fromkeys(q["reward"] for q in W["q"])); fig, ax = plt.subplots(figsize=(9, 3.8))
for m, col, dy in ((1536, "#f47230", -.12), (30000, "#257de0", .12)):
    for y, n in enumerate(names): x = np.array(next(q["each"] for q in W["q"] if q["reward"] == n and q["steps"] == m))[:, 0]; ax.plot(x, [y + dy] * len(x), "o", color=col, alpha=.35, ms=5); ax.plot(x.mean(), y + dy, "D", color=col, ms=8, label=f"kit's Q learner, {m} commands" if y == 0 else None)
ax.axvline(.943, color="#00b894", label="ours, 1536 commands"); ax.axvline(.951, color="#191919", ls=":", label="best possible"); ax.set_yticks(range(len(names)), names); ax.invert_yaxis(); ax.set_xlabel("exact builds"); ax.set_xlim(0, 1); ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, .5), frameon=False); plt.tight_layout(); plt.show()
print("price of one exposure unit, in builds -> exact, damage, exposure of the best possible policy"); [print(f"   {q['price']:.3f}   {q['each'][0]:.3f}  {q['each'][1]:.3f}  {q['each'][2]:.2f}") for q in W["price"]]
# %% [markdown]
# * A reward only at the end teaches little in 1536 commands; paying each step towards the target matters most.
# * An extra penalty for damage does not clearly help: damage already ends the attempt, so the build is lost anyway.
# * Making exposure expensive hardly changes the best possible policy here: the shortest way is also the safest.
# * A better model of the beam is worth more than any of these rewards.
#
# ## Limits
# The probabilities are synthetic (the kit says so). Our learner is told which sites are sensitive; the kit's Q learner is not. On larger structures our planner is not better than the kit's.
