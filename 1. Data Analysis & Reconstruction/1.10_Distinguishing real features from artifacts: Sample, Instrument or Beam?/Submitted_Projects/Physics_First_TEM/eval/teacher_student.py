"""P3b teacher-student on synthetic data (never any test series, not even unlabelled).

    python eval/teacher_student.py --teacher-sets v3 --pool v3pool [--out results/teacher_student.json]

Teacher: the synthetic-trained logistic on the 20 physics features (trained on the teacher sets).
Pool: a *new* set of v3 synthetic series (different seeds), soft-labelled by the teacher (its probabilities after
the material facts). Student: a small CNN on registered stacks (scripts/make_stacks.py: 4 Poisson z-maps of
consecutive registered differences + frame-0 contrast, 56x56) plus the 7 declared prior/metadata scalars,
trained with KL divergence to the teacher's soft labels. Control: the same student trained on the pool's true
(simulated) labels. Everything is evaluated on dev as an external test; seeds fixed (0, 1, 2) and reported.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import load_sim  # noqa: E402
from score_dev import bootstrap, official  # noqa: E402
from sib.models import MAIN, ORIGINS, SimModel, apply_facts  # noqa: E402

RAW = ROOT / "results" / "raw"
SETS = {"v1": "feat_v1.csv", "v2": "feat_v2.csv", "v3": "feat_v3.csv", "v3pool": "feat_v3pool.csv"}


class Student(nn.Module):
    def __init__(self, n_scalar=7):
        super().__init__()
        self.c1 = nn.Conv2d(5, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 64, 3, padding=1)
        self.s = nn.Sequential(nn.Linear(n_scalar, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128 + 32, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 3))

    def forward(self, x, s):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.relu(self.c3(x))
        x = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)  # mean + max: max catches a one-step local change
        return self.head(torch.cat([x, self.s(s)], 1))


def load_stack(path):
    d = np.load(path)
    return d["X"].astype(np.float32), d["S"], d["case"], d["specimen"], d["label"]


def facts_mask(specimen):
    m = np.ones((len(specimen), 3), np.float32)
    m[specimen == "mof", :2] = 0
    m[np.isin(specimen, ["au", "si", "sto"]), 2] = 0
    return m


def train(X, S, Y, seed, dev, epochs=25, soft=True):
    torch.backends.cudnn.deterministic = True  # reproducible seeds (first run was not: seed 1 gave 83.8 then 67.5)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    mu, sd = S.mean(0), S.std(0) + 1e-6
    net = Student().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, St, Yt = torch.tensor(X), torch.tensor((S - mu) / sd), torch.tensor(Y)
    n = len(X)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            x = Xt[idx].to(dev)
            if np.random.rand() < 0.5:  # vertical flip: physics-invariant (columns stay columns)
                x = torch.flip(x, [2])
            logp = F.log_softmax(net(x, St[idx].to(dev)), 1)
            loss = F.kl_div(logp, Yt[idx].to(dev), reduction="batchmean") if soft else F.nll_loss(logp, Yt[idx].argmax(1).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net, mu, sd


def predict(net, mu, sd, X, S, specimen, dev):
    with torch.no_grad():
        P = F.softmax(net(torch.tensor(X).to(dev), torch.tensor((S - mu) / sd).to(dev)), 1).cpu().numpy()
    P = P * facts_mask(specimen)
    return P / P.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-sets", nargs="+", default=["v3"])
    ap.add_argument("--pool", default="v3pool")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="results/teacher_student.json")
    ap.add_argument("--extra-seeds", type=int, default=0, help="also report single students for seeds 3..3+n (stability)")
    a = ap.parse_args()
    dev_t = "cuda" if torch.cuda.is_available() else "cpu"
    ch = pd.read_csv(RAW / "feat_challenge.csv")
    devdf = ch[ch.split == "dev"].reset_index(drop=True)
    Xd, Sd, cased, spd, _ = load_stack(RAW / "stack_dev.npz")
    assert list(cased) == list(devdf.case)
    t, sp = list(devdf.label), list(devdf.specimen)

    teacher = SimModel(MAIN, "logreg").fit(load_sim([RAW / SETS[s] for s in a.teacher_sets]))
    res = {"config": vars(a) | {"device": dev_t, "seeds": [0, 1, 2]}}

    def rep(name, p):
        s, ci = official(t, list(p), sp), bootstrap(t, list(p), sp)
        res[name] = {"all": s["all"], "contested": s["contested"], "final": s["final"], "ci": ci["final"]}
        print(f"{name:45s} all {s['all']:5.1f} contested {s['contested']:5.1f} final {s['final']:5.1f} [{ci['final'][0]:.1f}, {ci['final'][1]:.1f}]", flush=True)

    teacher_pred = ORIGINS[apply_facts(teacher.proba(devdf), devdf).argmax(1)]
    rep("teacher (logistic, features)", teacher_pred)
    preds = {"case": list(devdf.case), "teacher": list(teacher_pred)}
    pool = load_sim([RAW / SETS[a.pool]])
    Xp, Sp, casep, spp, labp = load_stack(RAW / f"stack_{a.pool}.npz")
    pool = pool.set_index("case").loc[list(casep)].reset_index()
    Psoft = apply_facts(teacher.proba(pool), pool).astype(np.float32)
    Yhard = np.eye(3, dtype=np.float32)[[list(ORIGINS).index(l) for l in labp]]
    res["teacher_agreement_with_pool_truth"] = float((Psoft.argmax(1) == Yhard.argmax(1)).mean())
    print("teacher accuracy on pool truth:", round(res["teacher_agreement_with_pool_truth"], 3))
    for tag, Y, soft in (("student (teacher soft labels)", Psoft, True), ("student control (true sim labels)", Yhard, False)):
        Ps = []
        for seed in (0, 1, 2):
            net, mu, sd = train(Xp, Sp, Y, seed, dev_t, a.epochs, soft)
            P = predict(net, mu, sd, Xd, Sd, spd, dev_t)
            Ps.append(P)
            rep(f"{tag} seed {seed}", ORIGINS[P.argmax(1)])
        rep(f"{tag} mean of 3 seeds", ORIGINS[np.mean(Ps, 0).argmax(1)])
        key = "student" if soft else "student_control"
        Pm = np.mean(Ps, 0)
        preds[key] = list(ORIGINS[Pm.argmax(1)])
        for j, o in enumerate(ORIGINS):
            preds[f"{key}_p_{o}"] = Pm[:, j].round(4).tolist()
        # post-hoc, declared: the same dose principle as the rules, imposed on the student's probabilities
        from v3_eval import impose
        pi = impose(Pm, devdf)
        preds[f"{key}_principle"] = list(pi)
        rep(f"{tag} + dose principle (post-hoc)", pi)
    pd.DataFrame(preds).to_csv(ROOT / "results" / "student_dev_predictions.csv", index=False)
    if a.extra_seeds:
        finals = []
        for seed in range(3, 3 + a.extra_seeds):
            net, mu, sd = train(Xp, Sp, Psoft, seed, dev_t, a.epochs, True)
            p_ = ORIGINS[predict(net, mu, sd, Xd, Sd, spd, dev_t).argmax(1)]
            finals.append(official(t, list(p_), sp)["final"])
        res["single_student_extra_seeds_final"] = finals
        print("single students, extra seeds: final", [round(x, 1) for x in finals], "median", round(float(np.median(finals)), 1))
    (ROOT / a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
