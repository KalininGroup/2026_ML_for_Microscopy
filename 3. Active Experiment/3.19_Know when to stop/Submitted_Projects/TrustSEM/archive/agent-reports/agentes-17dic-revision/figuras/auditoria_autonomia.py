"""Descriptive audit of SAVED results only (no training, no new evaluation). Reproduces the numbers cited in RESULTADO.md and
figuras/fig_autonomia_fisica.png. Usage: python3 figuras/auditoria_autonomia.py   (numpy, scipy, matplotlib)"""
import csv, collections
from pathlib import Path
import numpy as np
from scipy import stats
R = Path(__file__).resolve().parent.parent / "trabajo-3.19" / "resultados"
def L(p):
    d = list(csv.DictReader(open(R / p)))
    for r in d:
        for k, v in list(r.items()):
            try: r[k] = float(v)
            except ValueError: pass
    return d
m = lambda rs, c: float(np.mean([r[c] for r in rs])) if rs else float("nan")
n = L("robustez_n1/filas.csv"); b = {r["id"]: r for r in L("robustez/filas.csv")}
const = {r["specimen"]: r["pred"] for r in n if r["fallback"] == 1}          # fallback value = training mean
for r in n:
    r["const_err"] = 100 * abs(const[r["specimen"]] - r["truth"]); r["b_pred"] = b[r["id"]]["pred"]; r["b_err"] = b[r["id"]]["error_pp"]
    r["b_signed"] = 100 * (r["b_pred"] - r["truth"]); r["field"] = "|".join((r["specimen"], r["etching"], r["kind"]))
N = {r["id"]: r for r in n}
print("== A. N1 by kV on the SAME images (two-mode subset): N1 / constant / B ; share of images where N1 beats the constant")
for kv in (5, 10, 20):
    s = [r for r in n if r["voltage"] == kv and r["fallback"] == 0]; a = [r for r in n if r["voltage"] == kv]
    print("  %2d kV n=%d: N1 %.2f | const %.2f | B %.2f | N1<const %.0f%% | within 5 pp %.0f%% | >10 pp %.0f%% | Pearson(pred,truth) N1 %.2f, B %.2f | slope N1 %.2f, B %.2f" % (
        kv, len(s), m(s, "error_pp"), m(s, "const_err"), m(s, "b_err"), 100 * np.mean([r["error_pp"] < r["const_err"] for r in s]),
        100 * np.mean([r["error_pp"] <= 5 for r in s]), 100 * np.mean([r["error_pp"] > 10 for r in s]),
        np.corrcoef([r["pred"] for r in s], [r["truth"] for r in s])[0, 1], np.corrcoef([r["b_pred"] for r in a], [r["truth"] for r in a])[0, 1],
        np.polyfit([r["truth"] for r in s], [r["pred"] for r in s], 1)[0], np.polyfit([r["truth"] for r in a], [r["b_pred"] for r in a], 1)[0]))
# pooled Pearson is biased by leave-one-specimen-out (a constant = mean of the other two specimens is anti-correlated by construction): also centre within specimen
c10 = [r for r in n if r["voltage"] == 10]
print("  constant alone, pooled Pearson with truth at 10 kV: %.2f (construction artefact of holding one specimen out)" % np.corrcoef([r["truth"] for r in c10], [const[r["specimen"]] for r in c10])[0, 1])
for kvs, name in (((10, 20), "10-20 kV"), ((5,), "5 kV")):
    F = collections.defaultdict(list)
    for r in n:
        if r["voltage"] in kvs: F[r["field"]].append(r)
    t, a_, b_ = [], [], []
    for sp in sorted(const):
        rows = [(v[0]["truth"], np.mean([r["pred"] for r in v if r["fallback"] == 0]), np.mean([r["b_pred"] for r in v])) for k, v in F.items() if k.startswith(sp + "|") and any(r["fallback"] == 0 for r in v)]
        q = np.array(rows); q = q - q.mean(0); t += list(q[:, 0]); a_ += list(q[:, 1]); b_ += list(q[:, 2])
    print("  %s, field means centred within specimen (n=%d fields): Pearson N1 %.2f, B %.2f | slope N1 %.2f, B %.2f" % (name, len(t), np.corrcoef(t, a_)[0, 1], np.corrcoef(t, b_)[0, 1], np.polyfit(t, a_, 1)[0], np.polyfit(t, b_, 1)[0]))
print("== B. kV drift of the N1 fraction, paired by (field, SEM, dwell), both with two modes")
g = collections.defaultdict(dict)
for r in n: g[(r["field"], r["sem"], r["dwell"])][r["voltage"]] = r
D = collections.defaultdict(list)
for k, v in g.items():
    if 10 in v and 20 in v and v[10]["fallback"] == 0 and v[20]["fallback"] == 0: D[k[0]].append(100 * (v[20]["pred"] - v[10]["pred"]))
alld = np.concatenate(list(D.values())); fm = {k: float(np.mean(v)) for k, v in D.items()}
print("  10->20 kV: n=%d pairs, mean %+.2f pp, lower in %.0f%%; fields lower: %d/%d (sign test p=%.3f)" % (len(alld), alld.mean(), 100 * (alld < 0).mean(), sum(v < 0 for v in fm.values()), len(fm), stats.binomtest(sum(v < 0 for v in fm.values()), len(fm)).pvalue))
W = collections.defaultdict(list); i2 = L("i2_intervalo/filas.csv")
for r in i2:
    if r["kv"] == 10: W[N[r["id"]]["field"]].append(r["width_pp"])
f = sorted(fm); w = [np.mean(W[k]) for k in f]; d = [fm[k] for k in f]
print("  boundary density (I2 width, +-3 px, 10 kV) vs drift, 12 fields: Pearson %.2f, Spearman %.2f (p=%.3f)" % (np.corrcoef(w, d)[0, 1], *stats.spearmanr(w, d)))
for k in f: print("     %-30s width %.1f pp | drift %+.1f pp" % (k, np.mean(W[k]), fm[k]))
print("== C. I2 re-read (10-20 kV): coverage vs width vs error per specimen; side of the miss; boundary-equivalent error")
for sp in sorted(const):
    s = [r for r in i2 if r["specimen"] == sp and r["kv"] > 5]
    print("  %-11s n=%d inside %.0f%% | truth<lo %.0f%% | truth>hi %.0f%% | width %.1f pp | N1 |err| %.2f" % (sp, len(s), 100 * m(s, "inside"), 100 * np.mean([r["truth"] < r["lo"] for r in s]), 100 * np.mean([r["truth"] > r["hi"] for r in s]), m(s, "width_pp"), np.mean([N[r["id"]]["error_pp"] for r in s])))
eq = np.array([N[r["id"]]["error_pp"] / (r["width_pp"] / 6) for r in i2 if r["kv"] > 5])
print("  error expressed as a uniform boundary shift: median %.1f px, p75 %.1f, p90 %.1f" % (np.median(eq), np.percentile(eq, 75), np.percentile(eq, 90)))
print("== D. 136 dwell pairs (field, SEM, kV): N1 by fallback cell (low, high)")
g = collections.defaultdict(dict)
for r in n: g[(r["field"], r["sem"], r["voltage"], r["mag"])][r["dwell"]] = r
P = [(v["low"], v["high"]) for v in g.values() if "low" in v and "high" in v]
for cell in ((0, 0), (1, 0), (1, 1), (0, 1)):
    v = [(l, h) for l, h in P if (l["fallback"], h["fallback"]) == cell]
    if v: print("  cell %s n=%3d: low %.2f -> high %.2f | high wins %.0f%% | share of oracle ceiling %.2f pp | 5/10/20 kV: %s" % (cell, len(v), np.mean([l["error_pp"] for l, h in v]), np.mean([h["error_pp"] for l, h in v]), 100 * np.mean([h["error_pp"] < l["error_pp"] for l, h in v]), sum(l["error_pp"] - min(l["error_pp"], h["error_pp"]) for l, h in v) / len(P), [sum(l["voltage"] == k for l, h in v) for k in (5, 10, 20)]))
v = [(l, h) for l, h in P if l["fallback"] == 0 and h["fallback"] == 0 and l["voltage"] > 5]
print("  both two modes, 10-20 kV (n=%d): mean |pred_high - pred_low| = %.2f pp, median shift %+.2f" % (len(v), np.mean([100 * abs(h["pred"] - l["pred"]) for l, h in v]), np.median([100 * (h["pred"] - l["pred"]) for l, h in v])))
for kvs in ((5,), (10, 20)):
    v = [(l, h) for l, h in P if l["fallback"] == 1 and l["voltage"] in kvs]; rec = [(l, h) for l, h in v if h["fallback"] == 0]
    print("  flagged at low dwell, kV %s: n=%d; high dwell recovers two modes in %d (%.0f%%); error there %.2f -> %.2f; drops >=5 pp in %d; fields %d" % (kvs, len(v), len(rec), 100 * len(rec) / len(v), np.mean([l["error_pp"] for l, h in rec]), np.mean([h["error_pp"] for l, h in rec]), sum(l["error_pp"] - h["error_pp"] >= 5 for l, h in rec), len({l["field"] for l, h in rec})))
print("== E. B: the expensive view acts as a systematic shift; gain follows the sign of the existing bias")
x = np.array([l["b_signed"] for l, h in P]); y = np.array([l["b_err"] - h["b_err"] for l, h in P]); sh = np.array([100 * (h["b_pred"] - l["b_pred"]) for l, h in P])
print("  frozen forest, 136 pairs: shift %+.2f pp (up in %.0f%%), mean |shift| %.2f; corr(gain, signed_low) %.2f; high wins %.0f%% if low under, %.0f%% if low over; P(win)*|shift| = %.2f" % (sh.mean(), 100 * (sh > 0).mean(), np.abs(sh).mean(), np.corrcoef(x, y)[0, 1], 100 * (y[x < 0] > 0).mean(), 100 * (y[x > 0] > 0).mean(), (y > 0).mean() * np.abs(sh).mean()))
bi = L("claude_code_r2_R2-1/filas.csv"); ba = L("claude_code_r2_alta/filas.csv"); ni = L("raiz_n1_interno/filas.csv")
x2 = np.array([100 * (r["fraction"] - r["verdad"]) for r in bi]); y2 = np.array([r["error_pp"] - c["error_pp"] for r, c in zip(bi, ba)]); sh2 = np.array([100 * (c["fraction"] - r["fraction"]) for r, c in zip(bi, ba)])
print("  forest retrained per view, 24 internal rows: shift %+.2f pp, mean |shift| %.2f; corr(gain, signed_low) %+.2f; wins %d/%d if under, %d/%d if over" % (sh2.mean(), np.abs(sh2).mean(), np.corrcoef(x2, y2)[0, 1], (y2[x2 < 0] > 0).sum(), (x2 < 0).sum(), (y2[x2 > 0] > 0).sum(), (x2 > 0).sum()))
print("== F. checks: I1(b) accepts fallback rows; N1 internal bench fallback rows; Pearson internal")
for r in n: r["rk"] = abs(r["b_pred"] - r["pred"])
acc = []
for sp in sorted(const):
    s = sorted([r for r in n if r["specimen"] == sp], key=lambda r: r["rk"]); acc += s[:len(s) // 2 + len(s) % 2]
print("  I1(b): accepted n=%d MAE %.2f; fallback rows accepted %d of %d; mean |B-N1| fallback %.1f pp vs two-mode %.1f pp" % (len(acc), m(acc, "error_pp"), sum(r["fallback"] for r in acc), sum(r["fallback"] for r in n), 100 * m([r for r in n if r["fallback"] == 1], "rk"), 100 * m([r for r in n if r["fallback"] == 0], "rk")))
fb = [r for r in ni if r["risk"] == 1.0]
print("  N1 internal: MAE %.2f; fallback rows %s (errors %s); without them %.2f (n=%d); Pearson pred-truth N1 %.2f, B low %.2f" % (m(ni, "error_pp"), [r["roi"] for r in fb], [round(r["error_pp"], 2) for r in fb], m([r for r in ni if r["risk"] < 1], "error_pp"), sum(r["risk"] < 1 for r in ni), np.corrcoef([r["fraction"] for r in ni], [r["verdad"] for r in ni])[0, 1], np.corrcoef([r["fraction"] for r in bi], [r["verdad"] for r in bi])[0, 1]))
s = [r for r in n if r["voltage"] > 5 and r["fallback"] == 1]
print("  flag at 10-20 kV: n=%d in %d fields; Zeiss %d; low dwell %d; on those rows const %.2f, B %.2f" % (len(s), len({r["field"] for r in s}), sum("Zeiss" in r["sem"] for r in s), sum(r["dwell"] == "low" for r in s), m(s, "const_err"), m(s, "b_err")))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
col = {"AsCast": "#A33D2D", "Q980_0h_WC": "#4C6A92", "Q980_9h_AC": "#5B8C5A"}; mk = {5: "x", 10: "o", 20: "s"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); gf = collections.defaultdict(list)
for r in n: gf[(r["field"], r["voltage"])].append(r)
a = ax[0]; a.plot([15, 65], [15, 65], "k--", lw=.8); a.fill_between([15, 65], [10, 60], [20, 70], color="k", alpha=.07, label="±5 pp tolerance")
for (fd, kv), v in gf.items():
    t = 100 * v[0]["truth"]; w2 = [r for r in v if r["fallback"] == 0]
    if w2: a.scatter(t, 100 * np.mean([r["pred"] for r in w2]), marker=mk[kv], c=col[v[0]["specimen"]], s=45, alpha=.9 if kv > 5 else .5)
    if kv == 10: a.scatter(t, 100 * np.mean([r["b_pred"] for r in v]), marker="D", c="0.6", s=22)
for kv in mk: a.scatter([], [], marker=mk[kv], c="k", label="two-mode rule N1, %d kV" % kv)
a.scatter([], [], marker="D", c="0.6", label="pixel forest B, 10 kV")
a.set_xlabel("reference carbide area fraction (%)"); a.set_ylabel("predicted fraction (%), mean per field"); a.set_ylim(10, 100); a.legend(fontsize=7, loc="upper left")
a.set_title("(a) 12 fields x kV: N1 tracks the fraction at 10-20 kV,\nfails silently at 5 kV; B stays near its training level", fontsize=9)
a = ax[1]
for fd in sorted({k[0] for k in gf}):
    xs, ys = [], []
    for kv in (5, 10, 20):
        w2 = [r for r in gf.get((fd, kv), []) if r["fallback"] == 0]
        if w2: xs.append(kv); ys.append(np.mean([r["signed_pp"] for r in w2]))
    a.plot(xs, np.clip(ys, -40, 40), "-o", c=col[fd.split("|")[0]], lw=1, ms=4, alpha=.85)
a.axhspan(-5, 5, color="k", alpha=.07); a.axhline(0, c="k", lw=.6); a.set_xticks([5, 10, 20]); a.set_xlabel("accelerating voltage (kV)"); a.set_ylabel("N1 signed error (pp), images with two modes, clipped ±40")
for s_, c_ in col.items(): a.plot([], [], c=c_, label=s_)
a.legend(fontsize=7); a.set_title("(b) Apparent dark-phase fraction drifts with kV\n(same field, same mask): 10->20 kV lower in 10/12 fields", fontsize=9)
a = ax[2]; a.scatter(x, y, s=10, c="0.45", label="frozen forest, 136 dwell pairs (r=%.2f)" % np.corrcoef(x, y)[0, 1])
a.scatter(x2, y2, s=28, c="#A33D2D", marker="^", label="forest retrained per view, 24 internal rows (r=%.2f)" % np.corrcoef(x2, y2)[0, 1])
a.axhline(0, c="k", lw=.6); a.axvline(0, c="k", lw=.6); a.set_xlabel("signed error of the cheap (low-dwell) estimate (pp)"); a.set_ylabel("gain from the ~25x view (pp; >0 = helps)")
a.legend(fontsize=7, loc="lower center"); a.set_title("(c) Pixel forest B: whether the expensive view \"helps\" follows the SIGN\nof the existing bias (a ~2 pp systematic shift); exploratory", fontsize=9)
fig.text(0.5, 0.005, "Saved results only (277 BSE images = 12 fields, 3 specimens; not independent). Exploratory, descriptive.", ha="center", fontsize=7.5)
plt.tight_layout(rect=(0, 0.02, 1, 1)); plt.savefig(Path(__file__).resolve().parent / "fig_autonomia_fisica.png", dpi=140)
