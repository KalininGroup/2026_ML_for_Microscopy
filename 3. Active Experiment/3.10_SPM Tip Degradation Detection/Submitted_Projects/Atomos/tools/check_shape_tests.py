"""Check that code/team/shape_tests.py reproduces Eryn's scripts.
Runs both on the same scans with her exact windows and prints both numbers.
Usage: python tools/check_shape_tests.py scan_train_070 scan_train_082 ..."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from team.shape_tests import averaged, t5_lopsided, t9_flat_tops, t5c_columns, t4b_partners, t7b_speed, t9_band_ratio, is_grating, t7_grating, t8_pores  # noqa
for sid in sys.argv[1:]:
    d = np.load(ROOT / "cache" / "rows" / f"{sid}.npz"); on = int(d["onset_line"]); pix = float(d["pixel_size_nm"])
    z = averaged(d["trace"], d["retrace"])
    lop = t5_lopsided(z, pix, [y for y in range(100, 1024, 3) if y >= (on + 50 if on >= 0 else 200)])
    flat = t9_flat_tops(z, pix, [y for y in range(100, 1024, 3) if y >= (on + 50 if on >= 0 else 200)],
                        context_lines=range(100, 1024, 3))
    g0 = min(on + 50, 800) if on >= 0 else 500
    c_b, c_a = t5c_columns(z, pix, g0, g0 + 200)
    r_b, r_a, s_b, s_a = t4b_partners(z, pix, g0, g0 + 200)
    a0 = min(on + 50, 1000) if on >= 0 else 600
    L, R, dep = t7_grating(z, range(a0, min(a0 + 150, 1024), 3))
    p0 = min(on + 50, 900) if on >= 0 else 500
    sb, sa, ab, aa, hr = t8_pores(z, p0, min(p0 + 200, 1024))
    theirs = [subprocess.run([sys.executable, str(ROOT / "notebooks" / s), sid], capture_output=True, text=True, cwd=ROOT).stdout.strip()
              for s in ("lopsided_v2_test.py", "grating_edge_test.py", "pore_shape_test.py", "flat_top_test.py",
                                               "lopsided_columns_test.py", "ghost_side_test.py", "grating_speed_test.py")]
    print(f"{sid}: grating gate {is_grating(z)}")
    print(f"   T5 port: median z {lop:+.1f}   | Eryn: {theirs[0].split('|')[1].strip()}")
    print(f"   T9 port: median z {flat:+.1f}   | Eryn: {theirs[3].split('median z')[1].split('|')[0].strip()}")
    print(f"   T5c port: {c_b:.3f} -> {c_a:.3f} | Eryn: {theirs[4].split('|')[1].split('(')[0].replace('top/bottom lopsided','').strip()}")
    print(f"   T4b port: partners {r_b:.2f} -> {r_a:.2f} bias {s_b:.2f} -> {s_a:.2f} | Eryn: {' '.join(theirs[5].split('|')[1:3]).replace('partners/strong peak','').replace('side bias','bias').strip()}")
    if is_grating(z):
        rise, fin, Lf, Rf, Df, asy = t7b_speed(z)
        print(f"   T7b port: rise {rise:.0f} final L {Lf:+.1f} R {Rf:+.1f} depth {Df:.2f} asym {asy:.2f} | Eryn: {' '.join(theirs[6].split('|')[1:3]).strip()}")
    print(f"   T9 band/height {t9_band_ratio(z):.3f}")
    print(f"   T7 port: L {L:+.1f} R {R:+.1f} depth {dep:.2f} | Eryn: {' '.join(theirs[1].split('|')[1:3]).strip()}")
    print(f"   T8 port: same {sb:.2f}->{sa:.2f} w/h {ab:.2f}->{aa:.2f} | Eryn: {theirs[2].splitlines()[0].split('|')[1].strip()} ; {theirs[2].splitlines()[1].split('|')[2].strip()}")
