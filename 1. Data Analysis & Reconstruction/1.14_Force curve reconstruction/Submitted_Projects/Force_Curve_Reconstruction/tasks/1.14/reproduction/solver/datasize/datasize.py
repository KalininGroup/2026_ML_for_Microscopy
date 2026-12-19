"""Honest data size of one 100 x 100 map (10,000 curves), 15 of 150 points. Plain arithmetic on saved files, no data, no model run.

    python3 datasize/datasize.py        writes results/datasize.json and datasize/datasize.txt

Bytes per curve come from measurements/cost.txt (one channel int16 + 2 B stored baseline value):
  raw 302 B, ordinary lossless (difference, byte shuffle, zlib) 166 B, 15 kept samples as int16 32 B.
Model bytes: the simpler version 8,715 B (cost.txt, part D, formula in measurements/cost.py);
the final method from datasize/model_bytes.json (8 components, float32, made by datasize/model_bytes.py).
Total for N curves with C full calibration curves = C * full + (N - C) * 32 + model. The calibration curves are curves of the map itself,
stored at full size (raw 302 B) in the main column, and in a second column stored with ordinary lossless compression (166 B).
Accuracy next to each size is only a MEASURED value: the final method from measurements/ntrain_final_method_15.txt (development rows,
random calibration curves, mean of 5 draws, 5000 means every training curve of a fold, about 5,000-5,500), the simpler version from
measurements/cost.txt part B (development rows), 7000 from the final rows (final/locked.txt, rows 75-99, a different set of rows)."""
import json, pathlib, re
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent
N = 10_000; M = 15
cost = (ROOT / "measurements/cost.txt").read_text()
def grab(label):
    m = re.search(rf"^{re.escape(label)}\s+([\d.]+) B", cost, re.M); assert m, label; return float(m.group(1))
RAW = grab("drop the redundant deflection channel"); LOSSLESS = grab("  + difference, byte shuffle, zlib"); SHORT = grab("keep 15 int16, gauss-u")
assert (RAW, LOSSLESS, SHORT) == (302.0, 166.0, 32.0)
d = re.search(r"m=15: model (\d+) B", cost); SIMPLE_MODEL = int(d.group(1)); assert SIMPLE_MODEL == 4 * ((150 - M) * M + 150) + M == 8715
mb = json.loads((HERE / "model_bytes.json").read_text()); FINAL_MODEL = mb["final_method_total_bytes"]
# measured accuracy (curve error, % of range, median)
nt = (ROOT / "measurements/ntrain_final_method_15.txt").read_text()
fin_acc = {int(n): round(float(v), 2) for n, v in re.findall(r"m15 random n=\s*(\d+) A1: rmse ([\d.]+)", nt)}
lin_dev = float(re.search(r"m15 linear\s+rmse\s+([\d.]+)", nt).group(1))
simple_acc = {int(n): float(v) for n, v in re.findall(r"^gauss-u\s+spread\s+(\d+): rmse ([\d.]+)", cost, re.M)}
final_rows = json.loads((ROOT / "results/final_rows.json").read_text())["Forward|15"]
fin_acc[7000] = final_rows["ours"]["rmse"][0]
assert set(fin_acc) == {50, 200, 1000, 5000, 7000} and lin_dev == 5.7

def total(cal, short_model, cal_bytes): return cal * cal_bytes + (N - cal) * SHORT + short_model
def row(name, cal, model, acc, where):
    t = total(cal, model, RAW); t2 = total(cal, model, LOSSLESS)
    return dict(method=name, calibration_curves=cal, model_bytes=model, accuracy_curve_error_pct=acc, accuracy_rows=where,
                calibration_bytes_raw=cal * RAW, short_bytes=(N - cal) * int(SHORT), total_bytes=t, vs_raw=round(RAW * N / t, 2), vs_lossless=round(LOSSLESS * N / t, 2),
                total_bytes_calibration_lossless=t2, vs_raw_calibration_lossless=round(RAW * N / t2, 2), vs_lossless_calibration_lossless=round(LOSSLESS * N / t2, 2),
                break_even_curves_vs_lossless=round((cal * (RAW - SHORT) + model) / (LOSSLESS - SHORT)))
rows = [dict(method="raw, one channel", calibration_curves=0, model_bytes=0, accuracy_curve_error_pct=0.0, accuracy_rows="exact", total_bytes=int(N * RAW), vs_raw=1.0, vs_lossless=round(LOSSLESS / RAW, 2)),
        dict(method="ordinary lossless (difference, shuffle, zlib)", calibration_curves=0, model_bytes=0, accuracy_curve_error_pct=0.0, accuracy_rows="exact", total_bytes=int(N * LOSSLESS), vs_raw=round(RAW / LOSSLESS, 2), vs_lossless=1.0)]
rows.append(dict(method="straight lines through 15 even points, development rows", calibration_curves=0, model_bytes=0, accuracy_curve_error_pct=lin_dev, accuracy_rows="development rows 0-69",
                 total_bytes=int(N * SHORT), vs_raw=round(RAW / SHORT, 2), vs_lossless=round(LOSSLESS / SHORT, 2)))
rows.append(dict(method="straight lines through 15 even points", calibration_curves=0, model_bytes=0, accuracy_curve_error_pct=final_rows["linear"]["rmse"][0], accuracy_rows="final rows 75-99",
                 total_bytes=int(N * SHORT), vs_raw=round(RAW / SHORT, 2), vs_lossless=round(LOSSLESS / SHORT, 2)))
for c in (200, 500, 1000):
    rows.append(row("simpler version (one Gaussian, even points)", c, SIMPLE_MODEL, simple_acc[c], "development rows 0-69"))
for c in (50, 200, 1000, 5000):
    rows.append(row("final method", c, FINAL_MODEL, fin_acc[c], "development rows 0-69"))
rows.append(row("final method", 7000, FINAL_MODEL, fin_acc[7000], "final rows 75-99 (the headline model)"))
out = dict(curves=N, points=M, bytes_per_curve=dict(raw=RAW, lossless=LOSSLESS, short=SHORT), straight_lines_curve_error_dev=lin_dev,
           straight_lines_curve_error_final=final_rows["linear"]["rmse"][0], rows=rows,
           note="Total = calibration curves at full size + the other curves as 15 int16 values + model. Straight lines through the same 15 points need no calibration and no model "
                f"(total {int(N * SHORT)} B) but have {lin_dev} % curve error on the development rows and {final_rows['linear']['rmse'][0]} % on the final rows. Compare a final-method value only with the straight-lines value from the same rows (development 0-69: 5.70 against 1.25, 1.12, 1.06; final 75-99: 7.21 against 1.07). "
                "Reusing calibration curves for another map is NOT measured, and the new-material test shows it can fail.")
(ROOT / "results/datasize.json").write_text(json.dumps(out, indent=1) + "\n")
lines = [f"10,000 curves (one 100 x 100 map), 15 of 150 points. Raw {int(N*RAW):,} B, ordinary lossless {int(N*LOSSLESS):,} B, straight lines through 15 points {int(N*SHORT):,} B (no model, no calibration).",
         f"{'method':58s}{'calib':>6s}{'model B':>9s}{'curve err %':>12s}{'rows':>6s}{'total kB':>10s}{'vs raw':>8s}{'vs lossless':>12s}{'total kB, calib lossless':>26s}{'break-even curves':>19s}"]
for r in rows:
    lines.append(f"{r['method']:58s}{r['calibration_curves']:6d}{r['model_bytes']:9d}{r['accuracy_curve_error_pct']:12.2f}{ {'development':'dev','final':'final','exact':'-'}[r['accuracy_rows'].split(' ')[0]]:>6s}{r['total_bytes']/1e3:10.1f}{r['vs_raw']:7.2f}x{r['vs_lossless']:11.2f}x"
                 + (f"{r['total_bytes_calibration_lossless']/1e3:18.1f} ({r['vs_lossless_calibration_lossless']:.2f}x){r['break_even_curves_vs_lossless']:11,d}" if "total_bytes_calibration_lossless" in r else ""))
(HERE / "datasize.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
