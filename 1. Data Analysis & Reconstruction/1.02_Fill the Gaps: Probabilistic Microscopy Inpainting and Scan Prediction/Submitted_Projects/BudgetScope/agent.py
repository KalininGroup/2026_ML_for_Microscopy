"""Budgeted microscopy agent (Orin-style): proposes, logs, waits for approval.

The agent spends two budgets: measurement points and human expert reviews.
Every proposed action is written to a ledger (JSONL) with its reason and
budget state before it is executed. With --require-approval it stops and
asks; by default (demo mode) approvals are recorded as auto-approved so the
full session can be replayed and audited from the ledger alone.

Usage:
  python agent.py --measure-budget 256 --review-budget 10
  python agent.py --require-approval
"""
import argparse, json, time
import numpy as np
from experiment import GRID, load_grid, coords, fit_predict
from skimage.filters import threshold_otsu

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure-budget", type=int, default=256)
    ap.add_argument("--review-budget", type=int, default=10)
    ap.add_argument("--require-approval", action="store_true")
    ap.add_argument("--ledger", default="ledger.jsonl")
    args = ap.parse_args()

    img = load_grid("cell")
    Xall, yall = coords(), img.ravel()
    thr = threshold_otsu(img)
    rng = np.random.default_rng(0)
    measured = []
    for i in range(8):
        for j in range(8):
            measured.append((i * 10 + rng.integers(0, 10)) * GRID + (j * 10 + rng.integers(0, 10)))
    measured = list(dict.fromkeys(measured))

    ledger = open(args.ledger, "w")
    def log(event, **kw):
        rec = {"t": round(time.time(), 3), "event": event, **kw}
        ledger.write(json.dumps(rec) + "\n"); ledger.flush()
        print(json.dumps(rec))

    def approve(action, detail):
        log("propose", action=action, **detail)
        if args.require_approval:
            ans = input(f"Approve {action}? [y/N] ").strip().lower()
            ok = ans == "y"
        else:
            ok = True
        log("approval", action=action, approved=ok,
            mode="human" if args.require_approval else "auto-demo")
        return ok

    log("session_start", measure_budget=args.measure_budget,
        review_budget=args.review_budget, grid=GRID)
    # --- measurement phase: uncertainty + diversity batches of 32 ---
    while len(measured) < args.measure_budget:
        mu, std = fit_predict(Xall[measured], yall[measured], Xall)
        unmeasured = np.setdiff1d(np.arange(GRID * GRID), measured)
        score = std[unmeasured].copy(); cand = unmeasured.copy(); pick = []
        for _ in range(min(32, args.measure_budget - len(measured))):
            k = int(np.argmax(score)); pick.append(int(cand[k]))
            dist = np.sqrt(((Xall[cand] - Xall[cand[k]]) ** 2).sum(-1))
            score = score * (1 - np.exp(-(dist / 0.05) ** 2)); score[k] = -1
        if not approve("measure_batch", {
                "n_points": len(pick), "spent": len(measured),
                "budget": args.measure_budget,
                "reason": "highest GP uncertainty, diversity-discounted",
                "mean_uncertainty": round(float(std[pick].mean()), 4)}):
            log("session_stop", reason="approval denied"); return
        measured.extend(pick)
        log("measured", spent=len(measured), budget=args.measure_budget)

    mu, std = fit_predict(Xall[measured], yall[measured], Xall)
    pred = (mu.reshape(GRID, GRID) > thr)
    truth = (img > thr)
    acc0 = float(np.mean(pred == truth))
    log("scan_complete", spent=len(measured), accuracy_before_review=round(acc0, 4))

    # --- human review phase: route most uncertain tiles ---
    tile = 8
    prob = 1 / (1 + np.exp(-(mu.reshape(GRID, GRID) - thr) / 0.03))
    tiles = [(i, j) for i in range(GRID // tile) for j in range(GRID // tile)]
    def sl(t): return slice(t[0]*tile, (t[0]+1)*tile), slice(t[1]*tile, (t[1]+1)*tile)
    unc = {t: float(np.mean(1 - np.abs(prob[sl(t)] - 0.5) * 2)) for t in tiles}
    order = sorted(tiles, key=lambda t: -unc[t])
    cur = pred.copy()
    for k, t in enumerate(order[:args.review_budget]):
        if not approve("human_review_tile", {
                "tile": list(t), "spent": k, "budget": args.review_budget,
                "reason": "highest mean label uncertainty in tile",
                "uncertainty": round(unc[t], 4)}):
            log("session_stop", reason="approval denied"); return
        cur[sl(t)] = truth[sl(t)]  # human correction
        log("reviewed", spent=k + 1, budget=args.review_budget,
            accuracy=round(float(np.mean(cur == truth)), 4))
    log("session_end", measure_spent=len(measured),
        review_spent=min(args.review_budget, len(order)),
        accuracy_before_review=round(acc0, 4),
        accuracy_after_review=round(float(np.mean(cur == truth)), 4))
    ledger.close()

if __name__ == "__main__":
    main()
