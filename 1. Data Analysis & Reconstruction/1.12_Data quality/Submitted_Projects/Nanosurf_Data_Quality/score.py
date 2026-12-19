"""Score Nanosurf .nhf scans:  python score.py scan.nhf [more.nhf ...]
Six or more scans of one tip, in time order, also give a tip-wear verdict. Add --all for the other metrics of the ablation study. For a visual version: python app.py"""
import sys, advise, afmq
from extract import read_nhf
full = "--all" in sys.argv; done = []
for path in [p for p in sys.argv[1:] if p != "--all"]:
    o, m = read_nhf(path); r = afmq.score(o["topo_for"], o["topo_bac"], m["size_nm"]); a = advise.single(r); done.append((m["created"], r))
    print(f"{m['name']}: {a['do'].upper()}. {a['why']}\n   quality Q {r['Q']:.2f} | feedback blur {r['blur_nm']:.0f} nm | sharpness {r['tip_y']:.1f} dB across, {r['tip_x']:.1f} dB along")
    for w in r["warnings"]: print("   warning:", w)
    if full:
        import metrics, onepass
        p = metrics.panel(o["topo_for"], o["topo_bac"], m["size_nm"], None); print(f"   forward pass alone {onepass.score(o['topo_for'], m['size_nm'])['fidelity']:.2f} | " + ", ".join(f"{k} {p[k]:.2f}" for k in ("SSIM", "PSNR", "Ring correlation (FRC)", "Spectrum slope")))
if len(done) > 1: a = advise.series([r for _, r in sorted(done, key=lambda t: t[0])]); print(f"\nAll {len(done)} scans together: {a['do'].upper()}. {a['why']}")
