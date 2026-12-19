"""Self-driving replay on a real map: the measured spectra of a real panel are revealed one gate at a time.

No simulator here: each "measurement" returns a column of the published map (Wong et al. 2020, Fig. 1c). After each
spectrum the Court refits all 86 IPT cascades with the real-data settings (wide nuisance ranges, 10 meV high-pass,
|V| <= 50 mV, gate calibration not given). The theory is misspecified on real maps, so no likelihood probability is
trusted: the stopping rule is model-free, stop when the best cascade has stayed within a near hit of itself for
three consecutive spectra. We compare the answer with the full-map verdict and its bootstrap spread.

    python scripts/real_replay.py --panel wong2020/fig1c_low_res --budget 16 --out results/real_replay.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from court.library import Bank
from court.match import Matcher, Hypotheses
from court.real import REAL, load_panel, compare_grid
from court.autonomy import coarse_to_fine, near

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="wong2020/fig1c_low_res")
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--settle", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results" / "real_replay.json"))
    a = ap.parse_args()
    ds, pn = a.panel.split("/")
    R = json.loads((ROOT / "results" / "real.json").read_text())
    full = next(p for p in R["panels"] if p["dataset"] == ds and p["panel"] == pn)
    panel = load_panel(ds, pn)
    emax = min(panel["emax"], R["emax"])
    t0 = time.time()
    bank = Bank(compare_grid(emax), REAL["shifts"], highpass=R["highpass"])
    print(f"bank {time.time()-t0:.1f} s", flush=True)
    J = panel["didv"].shape[1]
    ref = (full["fit"]["theta"], full["fit"]["eps"], full["fit"]["w0w1"])
    boot = {n: p for n, p in zip(full["names"], full["p_boot"])}
    out = dict(panel=a.panel, label=full["label"], J=J, full_verdict=list(ref), settle=a.settle, budget=a.budget,
               published=full["published"]["theta"], policies={})
    for pol, order in (("c2f", coarse_to_fine(J)), ("sweep", list(range(J)))):
        steps, streak, stop = [], 0, None
        for n in range(1, a.budget + 1):
            cols = np.array(sorted(order[:n]))
            t1 = time.time()
            hyp = Hypotheses(REAL, gates=panel["gate"][cols])
            fit = Matcher(bank, hyp).fit(panel["didv"][:, cols], panel["bias"], panel["gate"][cols], kept=False)
            ci = int(np.nanargmax(fit["L"][:bank.n_grid]))
            ans = tuple(float(x) for x in bank.labels[ci])
            if steps and near(ans, tuple(steps[-1]["answer"])):
                streak += 1
            else:
                streak = 1
            rec = dict(n=n, answer=list(ans), name=bank.names[ci], near_full=bool(near(ans, ref)),
                       boot_share=float(boot.get(bank.names[ci], 0.0)), seconds=round(time.time() - t1, 1))
            steps.append(rec)
            if stop is None and streak >= a.settle:
                stop = n
            print(f"{pol} n={n:2d} {bank.names[ci]:26s} near full-map verdict: {rec['near_full']}  "
                  f"(bootstrap share {rec['boot_share']:.3f})  {rec['seconds']} s", flush=True)
        out["policies"][pol] = dict(order=[int(x) for x in order[:a.budget]], steps=steps, stop=stop)
    Path(a.out).write_text(json.dumps(out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
