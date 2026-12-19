"""Build tbg-ipt IPT_PARAMS JSONs at off-grid twist angles from the Calugaru et al. tables.

Source: Calugaru et al., arXiv:2303.03429, App. "Tables with numerical results", shipped in the arXiv
e-print as tables_for_arxiv_2.pdf (92 pages, two per angle, theta = 0.70..1.60 deg in steps of 0.02).
Page 2i holds the single-particle table (Table S(2i+4)) and the first half of the interaction table;
page 2i+1 the rest. pypdf quirk: the single-particle table text comes BEFORE its caption, and the angle
is only in the caption ("... and theta = 1.06 deg for the BM model."), so each page pair is anchored by
that caption AND by its index (0.70 + 0.02 i); a mismatch aborts.

Formulas copied from the shipped th1.06_xi10_eps6 / th1.10_xi10_eps6 params_json:
    k_theta = 2 |K| sin(theta/2), |K| = 1.703 A^-1      aM = 4 pi / (3 k_theta)
    Omega0  = sqrt(3)/2 aM^2                            V  = pi U_xi xi_A^2 / Omega0
    WAV     = (W1 + W3)/2                               interactions (U1 U2 W1 W3 J K, U_xi) x 6/eps
    v*, v*', v*'' : table eV A -> meV A (x 1000)        lambda_A = lambda_aM * aM
Only w0/w1 = 0.8 and xi = 10 nm (the shipped grid) are built.

Two stages, so the PDF parser (pypdf) and the validator (cascade_hunters) need not share an env:
    # 1. extract rows (needs pypdf; run with -I, the PDF is untrusted input)
    python -I scripts/build_offgrid_params.py extract /tmp/calugaru2023/src/tables_for_arxiv_2.pdf \
        --out /tmp/calugaru2023/rows_w0.8_xi10.json
    # 2. validate against BOTH shipped 1.06 and 1.10 cascades, then write runs/p_th*_eps*.json
    ./.venv/bin/python scripts/build_offgrid_params.py build /tmp/calugaru2023/rows_w0.8_xi10.json \
        --theta 1.12 1.14 1.16 --eps 6 8 --outdir runs
`build` refuses to write anything unless every thf value of th1.06_xi10_eps6 AND th1.10_xi10_eps6 is
reproduced to < 1e-4.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

K_ABS = 1.703            # |K|, A^-1 (BM model of the tables)
U_XI_10NM = 24.0         # meV at xi = 10 nm (tables' caption)
XI_A = 100.0             # 10 nm
W0W1 = "0.80"
XI_COL = 4               # xi/nm columns 2, 4, ..., 50 -> xi = 10 is index 4
SP_COLS = ("alpha1", "alpha2", "lambda1_aM", "lambda2_aM", "lambda_aM", "W_f_weight", "t0", "gamma", "M",
           "vstar_eVA", "vstarp_eVA", "vstarpp_eVA", "gamma_over_U1", "gamma_over_U2")
INT_ROWS = ("U1", "U2", "W1,2", "W3,4", "J", "K")
SOURCE = ("Calugaru et al., arXiv:2303.03429, App. 'Tables with numerical results' (tables_for_arxiv_2.pdf); "
          "BM model v_F = 5.944 eV A, |K| = 1.703 A^-1, w1 = 110 meV")
TOL = 1e-4
VALIDATE_ON = ("th1.06_xi10_eps6", "th1.10_xi10_eps6")


# ---------------------------------------------------------------- stage 1: PDF -> rows
def _floats(tokens):
    return [float(t.replace("−", "-")) for t in tokens]


def parse_pair(text1, text2, theta_expected):
    """Single-particle row (w0/w1 = 0.80) and xi = 10 nm interaction row (w0/w1 = 0.8) of one angle."""
    cap = re.search(r"and\s*θ\s*=\s*([0-9.]+)\s*°\s*for the BM model", text1)
    if not cap:
        raise ValueError(f"theta {theta_expected}: no 'theta = ... for the BM model' caption on page 1")
    theta_cap = float(cap.group(1))
    if abs(theta_cap - theta_expected) > 1e-9:
        raise ValueError(f"page index says theta {theta_expected}, caption says {theta_cap}")
    lines1 = [l.strip() for l in text1.splitlines()]
    hdr = next(i for i, l in enumerate(lines1) if l.startswith("w0/w1 α1"))
    sp = [l for l in lines1[hdr + 1:hdr + 12] if l.split()[:1] == [W0W1]]
    if len(sp) != 1:
        raise ValueError(f"theta {theta_cap}: expected one w0/w1 = {W0W1} single-particle row, got {sp}")
    vals = _floats(sp[0].split()[1:])
    if len(vals) != len(SP_COLS):
        raise ValueError(f"theta {theta_cap}: single-particle row has {len(vals)} numbers, want {len(SP_COLS)}")
    single = dict(zip(SP_COLS, vals))

    lines = lines1 + [l.strip() for l in text2.splitlines()]
    start = next(i for i, l in enumerate(lines) if l.startswith("ξ/nm"))
    blk = next(i for i in range(start, len(lines)) if lines[i] == "0.8")
    inter = {}
    for name, line in zip(INT_ROWS, lines[blk + 1:blk + 1 + len(INT_ROWS)]):
        tok = line.split()
        if tok[0] != name:
            raise ValueError(f"theta {theta_cap}: expected row {name}, got {line[:30]!r}")
        row = _floats(tok[1:])
        if len(row) != 25:
            raise ValueError(f"theta {theta_cap}: row {name} has {len(row)} xi columns, want 25")
        inter[name] = row[XI_COL]
    return dict(theta=theta_cap, w0w1=0.8, xi_nm=10, single_particle=single, interaction_eps6=inter)


def extract(pdf, out):
    import pypdf
    r = pypdf.PdfReader(pdf)
    if len(r.pages) != 92:
        raise ValueError(f"{pdf}: {len(r.pages)} pages, expected 92")
    rows = {}
    for i in range(46):
        theta = round(0.70 + 0.02 * i, 2)
        rows[f"{theta:.2f}"] = parse_pair(r.pages[2 * i].extract_text(), r.pages[2 * i + 1].extract_text(), theta)
    Path(out).write_text(json.dumps(dict(source=SOURCE, pdf=str(pdf), rows=rows), indent=1))
    print(f"extracted {len(rows)} angles ({min(rows)}..{max(rows)}) -> {out}")


# ---------------------------------------------------------------- stage 2: rows -> IPT_PARAMS
def build(row, eps):
    theta = row["theta"]
    sp, it = row["single_particle"], row["interaction_eps6"]
    s = 6.0 / eps
    k_theta = 2 * K_ABS * math.sin(math.radians(theta) / 2)
    aM = 4 * math.pi / (3 * k_theta)
    omega0 = math.sqrt(3) / 2 * aM ** 2
    u_xi = U_XI_10NM * s
    V = math.pi * u_xi * XI_A ** 2 / omega0
    inter = dict(U1=it["U1"] * s, U2=it["U2"] * s, W1=it["W1,2"] * s, W3=it["W3,4"] * s, J=it["J"] * s,
                 K=it["K"] * s)
    single = dict(gamma=sp["gamma"], M=sp["M"], t0=sp["t0"], vstar=sp["vstar_eVA"] * 1000,
                  vstarp=sp["vstarp_eVA"] * 1000, vstarpp=sp["vstarpp_eVA"] * 1000, lambda_aM=sp["lambda_aM"],
                  lambda_A=sp["lambda_aM"] * aM, lambda1_aM=sp["lambda1_aM"], lambda2_aM=sp["lambda2_aM"],
                  alpha1=sp["alpha1"], alpha2=sp["alpha2"], W_f_weight=sp["W_f_weight"])
    thf = dict(THETA=theta, GAMMA=single["gamma"], M=single["M"], VSTAR=single["vstar"], VSTARP=single["vstarp"],
               VSTARPP=single["vstarpp"], LAM_AM=single["lambda_aM"], U=inter["U1"], U2=inter["U2"],
               W1=inter["W1"], W3=inter["W3"], J=inter["J"], KDH=inter["K"], V=V, XI=XI_A,
               WAV=(inter["W1"] + inter["W3"]) / 2)
    return dict(source=SOURCE, point=dict(theta=theta, w0w1=0.8, xi_nm=10, eps=float(eps)),
                theta_interpolated=False, eps_scale=s,
                units="energies meV, velocities meV*A, lengths A unless *_aM",
                single_particle=single, interaction=inter,
                coulomb=dict(U_xi=u_xi, xi_A=XI_A, k_theta=k_theta, aM_A=aM, Omega0_A2=omega0, V0_over_Omega0=V,
                             Vq="V(q)/Omega0 = V0_over_Omega0 * tanh(|q| xi/2)/(|q| xi/2)"),
                unused_by_tbg_ipt=["t0 (f-f hopping, set to 0 in the THF model of tbg-ipt)"],
                thf=thf)


def validate(rows):
    """Max |diff| over every thf key (and every numeric single_particle/interaction/coulomb key) of each shipped file."""
    import numpy as np
    from cascade_hunters.io import data_dir
    ok = True
    for name in VALIDATE_ON:
        P = json.loads(str(np.load(data_dir() / f"theory/ipt/{name}.npz")["params_json"]))
        theta, eps = P["point"]["theta"], P["point"]["eps"]
        mine = build(rows[f"{theta:.2f}"], eps)
        if set(mine["thf"]) != set(P["thf"]):
            print(f"  {name}: thf key mismatch {set(mine['thf']) ^ set(P['thf'])}")
            ok = False
            continue
        d_thf = {k: abs(mine["thf"][k] - P["thf"][k]) for k in P["thf"]}
        d_all = {f"{sec}.{k}": abs(mine[sec][k] - v) for sec in ("single_particle", "interaction", "coulomb")
                 for k, v in P[sec].items() if isinstance(v, (int, float))}
        worst = max(d_thf, key=d_thf.get)
        worst_all = max(d_all, key=d_all.get)
        passed = d_thf[worst] < TOL and d_all[worst_all] < TOL
        ok &= passed
        print(f"  {name}: {len(d_thf)} thf values, max |diff| = {d_thf[worst]:.3e} ({worst}); "
              f"{len(d_all)} other values, max |diff| = {d_all[worst_all]:.3e} ({worst_all}) -> "
              f"{'PASS' if passed else 'FAIL'}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("pdf")
    e.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("rows")
    b.add_argument("--theta", nargs="+", type=float, required=True)
    b.add_argument("--eps", nargs="+", type=float, required=True)
    b.add_argument("--outdir", default="runs")
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        return extract(a.pdf, a.out)
    rows = json.loads(Path(a.rows).read_text())["rows"]
    print(f"validation gate (< {TOL:g}) against shipped {', '.join(VALIDATE_ON)}:")
    if not validate(rows):
        print("GATE FAILED: no parameter files written")
        return 1
    out = Path(a.outdir)
    out.mkdir(exist_ok=True)
    for th in a.theta:
        if f"{th:.2f}" not in rows:
            raise SystemExit(f"theta {th} is not a table node (0.70..1.60 step 0.02); interpolation not implemented")
        for eps in a.eps:
            P = build(rows[f"{th:.2f}"], eps)
            path = out / f"p_th{th:.2f}_eps{eps:g}.json"
            path.write_text(json.dumps(P, indent=1))
            print(f"\n{path}\n" + json.dumps(dict(point=P["point"], thf=P["thf"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
