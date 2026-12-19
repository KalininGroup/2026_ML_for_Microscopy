"""Build a small dataset in the layout of the Hugging Face dataset, from tbg-ipt sweep folders.

Used to test the whole pipeline end to end without the official data (for example where huggingface.co is not
reachable), and to add new cascades computed off the grid. Pseudo-experiments are drawn exactly as the official set
(`_pseudo_set.main`): uniform cascade, profiles balanced per level, params_for(..., jitter=(0.7, 1.3)), Wong 2020
low-resolution grid, arrays saved as float32.

    python tools/make_local_dataset.py --out /tmp/chdata \
        --cascade th1.05_w0.8_xi10_eps5=runs/eps5 --cascade th1.05_w0.8_xi10_eps6=runs/eps6 \
        --n 20 --seed 7
    CASCADE_HUNTERS_DATA=/tmp/chdata python -m cascade_hunters.hunt.predict --split dev --out dev.csv

Cascade names follow the official pattern th<theta>[_w<w0w1>]_xi<xi>_eps<eps>.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade_hunters._pseudoexp import Grid, make_pseudo        # noqa: E402
from cascade_hunters._pseudo_set import PROFILES, LEVELS, params_for, label, DV   # noqa: E402


def write_theory(out, name, run_dir, params_file=None):
    files = sorted(Path(run_dir).glob("nu_*.npz"))
    R = {}
    for f in files:
        r = np.load(f)
        if bool(r["converged"]):
            R[round(float(f.stem[3:]), 3)] = r
    nus = np.array(sorted(R))
    w = R[nus[0]]["w"]
    Af = np.array([-R[n]["Gloc"][:, 8:].imag.sum(1) / np.pi for n in nus], dtype=np.float32)
    Ac = np.array([-R[n]["Gloc"][:, :8].imag.sum(1) / np.pi for n in nus], dtype=np.float32)
    pj = Path(params_file).read_text() if params_file else "{}"
    d = Path(out) / "theory/ipt"; d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{name}.npz", w=w, nu=nus, A_f=Af, A_c=Ac, params_json=pj, T_K=float(R[nus[0]]["T"]),
             solver="THF+DMFT(IPT, real axis)", mu=np.array([float(R[n]["mu"]) for n in nus]),
             n_f=np.array([float(R[n]["nf"]) for n in nus]), sigma=np.array([R[n]["sig"] for n in nus]))
    lab = label(name)
    return dict(name=name, theta=lab["theta"], eps=lab["eps"], w0w1=lab["w0w1"], xi_nm=lab["xi_nm"],
                T_K=float(R[nus[0]]["T"]), n_points=len(nus), nu_max=float(nus[-1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cascade", action="append", required=True, help="name=run_dir[:params.json]")
    ap.add_argument("--n", type=int, default=20, help="pseudo-experiments per level and split")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_nu_gap", type=float, default=0.31, help="0.151 in the official set; larger here "
                    "because local sweeps can miss a non-converged filling")
    a = ap.parse_args()
    out = Path(a.out)
    rows = []
    for spec in a.cascade:
        name, rest = spec.split("=", 1)
        run, _, pf = rest.partition(":")
        rows.append(write_theory(out, name, run, pf or None))
    with open(out / "theory/ipt/index.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import os
    os.environ["CASCADE_HUNTERS_DATA"] = str(out)
    from cascade_hunters.io import load_theory
    names = [r["name"] for r in rows]
    cas = {n: load_theory(n) for n in names}
    rng = np.random.default_rng(a.seed)
    k = 0
    for split in ("dev", "test"):
        answers = []
        for level, scale in LEVELS.items():
            profs = [list(PROFILES)[i % len(PROFILES)] for i in range(a.n)]
            rng.shuffle(profs)
            for prof in profs:
                name = names[rng.integers(len(names))]
                while True:
                    seed = int(rng.integers(2**31)); r = np.random.default_rng(seed)
                    p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
                    try:
                        pe = make_pseudo(cas[name], p, Grid.like("wong2020-low"), r, max_nu_gap=a.max_nu_gap)
                        break
                    except ValueError:
                        continue
                pid = f"pe_{k:04d}"; k += 1
                d = out / "pseudo" / split / pid; d.mkdir(parents=True, exist_ok=True)
                for key in ("bias", "gate", "didv", "current"):
                    np.save(d / f"{key}.npy", pe[key].astype(np.float32))
                (d / "meta.json").write_text(json.dumps(dict(
                    id=pid, level=level, units=dict(bias="mV", gate="V", didv="nS", current="nA"),
                    layout="arrays (n_bias, n_gate)", nominal_gate_calibration=dict(V_cnp=0.0, dV_per_nu=DV),
                    setpoint=dict(V_set=p["V_set"], I_set=p["I_set"])), indent=1))
                lab = label(name)
                answers.append(dict(id=pid, level=level, theta=lab["theta"], eps=lab["eps"], w0w1=lab["w0w1"],
                                    cascade=name, profile=prof))
                t = out / "truth" / split; t.mkdir(parents=True, exist_ok=True)
                (t / f"{pid}.json").write_text(json.dumps(dict(answers[-1], params=p, seed=seed), indent=1))
        fn = out / "pseudo" / split / "answers.csv" if split == "dev" else out / "truth" / "test_answers.csv"
        with open(fn, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(answers[0])); wr.writeheader(); wr.writerows(answers)
        print(f"{split}: {len(answers)} pseudo-experiments")
    print(f"dataset in {out}: {len(names)} cascades")


if __name__ == "__main__":
    main()
