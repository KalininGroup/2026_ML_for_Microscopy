# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
# ---

# %% [markdown]
# # Combining the quality features into one score, without the ground truth (T013)
#
# The T011 features each look at one kind of error: a crack outside the lamella, a boundary that misses the edge in
# the image, speckles, and so on. To pick a label we need one number per label. This notebook shows how that number
# is made and how we checked it, **without the key and without any ground truth**.
#
# **The idea.** We take our own predictions and make copies of them. Some copies are damaged on purpose (a boundary
# moved, a blob added, cracks deleted); they should score lower. Others only change the image (noise, contrast) and
# should score the same. A small gradient-boosted classifier learns to tell the originals from the damaged copies,
# using the quality features and a few context variables (object size, image noise). Its probability of "original"
# is the score. Two rules keep it honest:
# - **Monotone:** a better value on a quality feature can never lower the score.
# - **Shallow:** depth 2, few leaves. A deep model would learn the traces our damage functions leave, not quality.
#
# The design and its reasons are in `notes/max_combining_draft.md`; the code is `hack.common.combine` (shared with
# sam for the 3D scores) and `scripts/combine_scores.py`.
#
# **Where the copies come from.** The real copies table is made by T015. Until it exists, section 2 uses a scratch
# table made only to exercise the code (60 images, label damages only, each image its own fold group). Its numbers
# are not results: the look-alike groups and the image nuisances are missing, so they overstate how well it does.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hack.common import combine, paths
from hack.common import combine_checks as cc

TRAINING = paths.results("training", "fibsem_copies.parquet")
SCRATCH = paths.results("scratch", "fibsem_copies_scratch.parquet")
COPIES = TRAINING if TRAINING.exists() else SCRATCH
print("copies table:", COPIES, "(scratch, not results)" if COPIES == SCRATCH else "(T015)")

# %% [markdown]
# ## 1. A table with known answers
#
# Before trusting the combiner on real data we give it a fake table where we know what it should find
# (`combine_checks.fake_copies`):
# - `q_edge` drops under every damage, and is missing (NaN) in 10% of rows, as a feature that does not apply;
# - `q_texture` drops under damage **only for small objects** (`ctx_size` below 0.5): a weight that depends on context;
# - `q_noise` does not respond to damage at all;
# - image-nuisance copies move `q_texture` and `q_noise` a little but are not errors.
#
# Each look-alike group shares a level, so a model that saw one member of a group in training would look better than
# it is. The folds below therefore hold out whole groups.

# %%
fake = cc.fake_copies()
fake_model = combine.fit(fake)
cv = cc.group_cv(fake, n_folds=5)
cv.groupby("method")[["auc", "pair_acc", "nuisance_drop"]].agg(["mean", "std"]).round(3)

# %% [markdown]
# `pair_acc` is the share of damaged copies that score below their own original, averaged over predictions: the
# closest thing to "picks the better label". The combiner is above the equal-weight baseline (`equal_rank`: mean
# percentile of each feature among the originals, every feature counting the same), because equal weights give the
# noise feature as much say as the useful ones.
#
# The partial dependence plots show how the score moves with one feature while the others stay as they are, split by
# object size. `q_texture` should only matter for the small objects (first bin) and `q_noise` should be flat.

# %%
orig = fake[fake["copy_kind"] == "original"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
for ax, f in zip(axes, ["q_edge", "q_texture", "q_noise"]):
    t = cc.partial_dependence(fake_model, orig, f, by="ctx_size", n_bins=2)
    for b, g in t.groupby("bin", sort=False):
        ax.plot(g["value"], g["score"], label=f"ctx_size {b}")
    ax.set_title(f)
    ax.set_xlabel("feature value")
axes[0].set_ylabel("mean score")
axes[0].legend(fontsize=8)
plt.tight_layout()

# %% [markdown]
# The second way to get weights needs no copies at all: each feature is treated as a noisy judge of the same unknown
# quality, and its weight is how well it agrees with the others (the leading eigenvector of their rank correlations,
# as in the spectral meta-learner). It is a cross-check. If it and the trained importances disagree badly, either the
# copies teach something the real predictions do not show, or the features agree for a reason other than quality.

# %%
pd.DataFrame({"importance": cc.importance(fake_model, fake), "spectral": cc.spectral_weights(orig, min_pairs=5)}).round(3)

# %% [markdown]
# ## 2. FIB-SEM copies
#
# Same checks on FIB-SEM. `fit` in `scripts/combine_scores.py` runs all of them and saves the model; here we load its
# check tables to look at them. The folder is the scratch one until T015's table exists.

# %%
MODEL_DIR = paths.results("combiner", "fibsem") if COPIES == TRAINING else paths.results("scratch", "combiner_fibsem")
copies = pd.read_parquet(COPIES)
print(len(copies), "copies;", copies["copy_kind"].value_counts().to_dict(), ";", copies["group"].nunique(), "groups")
cvf = pd.read_csv(MODEL_DIR / "check_group_cv.csv")
cvf.groupby("method")[["auc", "pair_acc", "nuisance_drop"]].agg(["mean", "std", "min"]).round(3)

# %% [markdown]
# **Leave one damage out.** For each damage, the combiner is trained without it and tested on it (`unseen`), next to
# the same test when it was seen in training (`seen`). A large gap means the score learned that damage, not quality,
# and would miss a kind of error the models make that we did not think of.

# %%
lko = pd.read_csv(MODEL_DIR / "check_leave_damage_out.csv")
lko.groupby(["damage", "setting"])["pair_acc"].mean().unstack().round(3)

# %% [markdown]
# **Which features carry the score.** Permutation importance (how much the AUC drops when a feature is shuffled) next
# to the spectral weight from agreement alone.

# %%
w = pd.read_csv(MODEL_DIR / "check_weights.csv", index_col="feature")
w.sort_values("importance_in_sample", ascending=False).head(20).round(3)

# %% [markdown]
# **How each top feature moves the score**, split into three bins of the most important context column.

# %%
plt.figure(figsize=(16, 7))
plt.imshow(plt.imread(MODEL_DIR / "pdp.png"))
plt.axis("off");

# %% [markdown]
# ## 3. Scores of the 676 labels
#
# `score` loads the frozen model and scores the T011 feature table. Below: how spread the scores are within an image
# (a picker needs them to differ between the four slots) and how often each slot is picked. Which slot is right is
# not known here: the key is read once, at the end, and nothing is tuned after it.

# %%
scores = pd.read_parquet(MODEL_DIR / "scores.parquet")
comb = scores[scores["method"] == "combiner"]
spread = comb.groupby("volume")["score"].agg(lambda s: s.max() - s.min())
print("score range within an image: median", round(spread.median(), 3), ", images with range < 0.01:",
      int((spread < 0.01).sum()), "of", len(spread))
picks = pd.read_csv(MODEL_DIR / "fibsem_picks.csv")
picks["slot"].value_counts().sort_index()
