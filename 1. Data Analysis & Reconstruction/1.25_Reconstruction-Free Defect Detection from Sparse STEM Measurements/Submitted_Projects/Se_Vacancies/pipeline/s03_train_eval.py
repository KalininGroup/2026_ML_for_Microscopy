import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier

# --- settings ---
ROOT = Path(__file__).resolve().parent.parent
FEAT = ROOT / "work" / "features"
OUT = ROOT / "work" / "results"
TRAIN = list(range(1, 36))      # every frame the earlier study ever looked at
TEST = list(range(36, 108))     # 72 frames never used before this step
FOLDS = 5
NMS_R = 8.0
MATCH_R = 5.0
SEED = 0
PROB_GRID = np.round(np.concatenate([[0.01, 0.02, 0.03, 0.04], np.arange(0.05, 0.96, 0.025)]), 3)
DIRECT_GRID = np.round(np.arange(0.5, 10.01, 0.25), 2)
HARM_GRID = np.round(np.arange(0.1, 5.01, 0.1), 2)
HGB = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
           l2_regularization=1.0, random_state=SEED)
METHODS = ["direct_rule", "direct_learned", "harmonic_rule", "harmonic_learned"]

OUT.mkdir(parents=True, exist_ok=True)
mask_names = [r["name"] for r in json.loads((ROOT / "work" / "masks" / "masks.json").read_text())]
data = {}
for i in TRAIN + TEST:
    data[i] = dict(np.load(FEAT / ("img%03d.npz" % i)))

summary = []
per_image = []
kept = {}
preds = {}
for name in mask_names:
    for method in METHODS:
        family = "direct" if method.startswith("direct") else "harm"
        learned = method.endswith("learned")
        grid = PROB_GRID
        if not learned:
            grid = DIRECT_GRID if family == "direct" else HARM_GRID

        # --- scores: out-of-fold for training frames, final model for test frames ---
        scores = {}
        predict_seconds = {}
        if learned:
            fold_of = {img: k % FOLDS for k, img in enumerate(TRAIN)}
            for k in range(FOLDS):
                fit_ids = [i for i in TRAIN if fold_of[i] != k]
                X = np.vstack([data[i][name + "__" + family] for i in fit_ids])
                y = np.concatenate([data[i][name + "__pos"] for i in fit_ids])
                model = HistGradientBoostingClassifier(**HGB).fit(X, y)
                for i in TRAIN:
                    if fold_of[i] == k:
                        scores[i] = model.predict_proba(data[i][name + "__" + family])[:, 1]
            X = np.vstack([data[i][name + "__" + family] for i in TRAIN])
            y = np.concatenate([data[i][name + "__pos"] for i in TRAIN])
            model = HistGradientBoostingClassifier(**HGB).fit(X, y)
            for i in TEST:
                t0 = perf_counter()
                scores[i] = model.predict_proba(data[i][name + "__" + family])[:, 1]
                predict_seconds[i] = perf_counter() - t0
        else:
            for i in TRAIN + TEST:
                scores[i] = data[i][name + "__" + family][:, 2]
                predict_seconds[i] = 0.0

        # --- NMS + one-to-one matching at every threshold, per image ---
        counts = {}
        for i in TRAIN + TEST:
            cand = data[i][name + "__cand"].astype(float)
            gt = data[i]["gt"]
            gcls = data[i]["gt_class"]
            s = scores[i]
            order = np.argsort(-s, kind="stable")
            tree = cKDTree(cand)
            blocked = np.zeros(len(cand), bool)
            keep = []
            for j in order:
                if s[j] < grid[0]:
                    break
                if blocked[j]:
                    continue
                keep.append(j)
                blocked[tree.query_ball_point(cand[j], NMS_R)] = True
            keep = np.array(keep, int)
            near_any = np.zeros(len(cand), bool)
            if len(gt):
                near_any = cKDTree(gt).query(cand, distance_upper_bound=MATCH_R)[0] <= MATCH_R
            rows = []
            for t in grid:
                sel = keep[s[keep] >= t]
                pred = cand[sel]
                tp = 0
                err = 0.0
                cls_tp = np.zeros(3)
                near_p = near_any[sel]
                if near_p.any():
                    # only predictions with a target within MATCH_R can be matched
                    pp = pred[near_p]
                    d = np.hypot(pp[:, None, 0] - gt[None, :, 0], pp[:, None, 1] - gt[None, :, 1])
                    cols = np.flatnonzero((d <= MATCH_R).any(axis=0))
                    d = d[:, cols]
                    cost = np.where(d <= MATCH_R, d, 1e6)
                    r, c = linear_sum_assignment(cost)
                    ok = cost[r, c] < 1e6
                    tp = int(ok.sum())
                    err = float(d[r[ok], c[ok]].sum())
                    for g in cols[c[ok]]:
                        cls_tp[gcls[g]] += 1
                rows.append([tp, len(pred) - tp, len(gt) - tp, err] + list(cls_tp)
                            + [np.sum(gcls == 0), np.sum(gcls == 1), np.sum(gcls == 2)])
            counts[i] = np.array(rows)
            kept[i] = (cand[keep], s[keep])

        # --- choose the threshold on training frames only (max F1), apply to test ---
        tr = sum(counts[i] for i in TRAIN)
        f1_train = 2 * tr[:, 0] / np.maximum(2 * tr[:, 0] + tr[:, 1] + tr[:, 2], 1)
        ti = int(np.argmax(f1_train))
        te = sum(counts[i][ti] for i in TEST)
        tp, fp, fn, err = te[:4]
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        times = []
        for i in TEST:
            sel = kept[i][1] >= grid[ti]
            preds["%s__%s__%d" % (name, method, i)] = kept[i][0][sel].astype(np.int16)
            t = data[i][name + "__time"]
            times.append(t[0] + (t[1] if family == "direct" else t[2]) + predict_seconds[i])
            per_image.append(dict(mask=name, method=method, image=i,
                                  tp=int(counts[i][ti][0]), fp=int(counts[i][ti][1]),
                                  fn=int(counts[i][ti][2]), err=float(counts[i][ti][3]),
                                  tp_blue=int(counts[i][ti][4]), tp_green=int(counts[i][ti][5]),
                                  n_blue=int(counts[i][ti][7]), n_green=int(counts[i][ti][8])))
        row = dict(mask=name, method=method, threshold=float(grid[ti]),
                   train_f1=float(f1_train[ti]), tp=int(tp), fp=int(fp), fn=int(fn),
                   precision=float(prec), recall=float(rec), f1=float(f1),
                   loc_err_px=float(err / max(tp, 1)),
                   recall_blue=float(te[4] / max(te[7], 1)), recall_green=float(te[5] / max(te[8], 1)),
                   n_blue=int(te[7]), n_green=int(te[8]),
                   seconds_per_frame=float(np.median(times)))
        summary.append(row)
        print("%-10s %-17s thr=%5.3f  P=%.3f R=%.3f F1=%.3f  err=%.2fpx  Rblue=%.2f Rgreen=%.2f  %.1fs" % (
            name, method, row["threshold"], prec, rec, f1, row["loc_err_px"],
            row["recall_blue"], row["recall_green"], row["seconds_per_frame"]), flush=True)

(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
(OUT / "per_image.json").write_text(json.dumps(per_image))
np.savez_compressed(OUT / "test_predictions.npz", **preds)
print("saved", OUT)
