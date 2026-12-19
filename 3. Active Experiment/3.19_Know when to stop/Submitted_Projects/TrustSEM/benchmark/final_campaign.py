# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""E1 (measurand: magenta vs magenta+green) and E2 (N1 on tiles outside the central crop). See PROTOCOL-AUTONOMY.md. CPU, no training."""
import csv, os, sys, io
from pathlib import Path
import numpy as np
from PIL import Image
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
os.environ["EXTRA"] = "0"
import raiz_n1_fable as n1, extra_data, harness
L = lambda p: list(csv.DictReader(open(p)))
VERDE = (0, 255, 0); MAGENTA = (255, 0, 255)
salida = AQUI / "results/campana_final"; salida.mkdir(parents=True, exist_ok=True)

def leer(ex, id_):
    with Image.open(io.BytesIO(ex._z.read(f"Images/{id_}.png"))) as im: img = np.asarray(im.convert("RGB"))[..., 0]
    with Image.open(io.BytesIO(ex._z.read(f"Masks/{id_}_Mask.png"))) as im: rgb = np.asarray(im.convert("RGB"))
    return img, rgb

def e1():
    rows = [r for r in L(AQUI / "results/robustez_n1/filas.csv") if r["fallback"] == "0" and r["voltage"] in ("10", "20")]
    ids = {r["specimen"]: [] for r in rows}
    camp = {}
    for r in rows:
        ex = extra_data.DatosExtra({r["specimen"]})
        img, rgb = leer(ex, r["id"]); h, w = img.shape; sh, sw = min(1024, h), min(1024, w); t, l = (h - sh) // 2, (w - sw) // 2
        c = rgb[t:t + sh, l:l + sw]; mag = np.all(c == MAGENTA, -1).mean(); ver = np.all(c == VERDE, -1).mean()
        key = (r["specimen"], r["kind"], r["etching"], r["mag"], r["sem"] if "sem" in r else "")
        camp.setdefault((r["specimen"], r["kind"], r["etching"]), []).append((float(r["pred"]), mag, ver))
    print("E1 (por campo: muestra | tipo | ataque; n imágenes; N1−f_eut ; N1−f_osc ; f_verde):")
    out = []
    for k in sorted(camp):
        a = np.array(camp[k]); b1 = 100 * (a[:, 0] - a[:, 1]).mean(); b2 = 100 * (a[:, 0] - a[:, 1] - a[:, 2]).mean()
        print("   %-12s %-8s %-8s n=%2d  sesgo vs eutéctico %+6.1f  vs eut+verde %+6.1f  verde %.1f%%" % (k + (len(a), b1, b2, 100 * a[:, 2].mean())))
        out.append((k, b1, b2, 100 * a[:, 2].mean()))
    return out

def e2():
    ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
    meta = extra_data._leer_meta(extra_data.XLSX)
    filas = []
    for ret in sorted({r["specimen"] for r in ds.regions}):
        m = n1.Metodo(); m.fit(harness.VistaEntrenamiento(ds, [r for r in ds.regions if r["specimen"] != ret]))
        ex = extra_data.DatosExtra({ret})
        cand = [f for f in ex.filas(detector="BSE", dwell="low") if f["voltage"] == 10000 and f["sem"].startswith("Helios")]
        vistos = set()
        for f in cand:
            clave = (f["kind"], f["etching"], f["mag"])
            if clave in vistos: continue
            vistos.add(clave)
            try: img, rgb = leer(ex, f["id"])
            except FileNotFoundError: continue
            mk = np.all(rgb == MAGENTA, -1); h, w = img.shape; sh, sw = min(1024, h), min(1024, w); t0, l0 = (h - sh) // 2, (w - sw) // 2
            T = 512
            for y in range(0, h - T + 1, T):
                for x in range(0, w - T + 1, T):
                    if not (y + T <= t0 or y >= t0 + sh or x + T <= l0 or x >= l0 + sw): continue   # overlaps the central crop
                    seg, info = n1.segmentar(img[y:y + T, x:x + T], m.oscuro); v = float(mk[y:y + T, x:x + T].mean())
                    fb = seg is None; p = m.media if fb else float(seg.mean())
                    filas.append(dict(specimen=ret, id=f["id"], kind=f["kind"], etching=f["etching"], y=y, x=x, truth=round(v, 5), pred=round(p, 5), fallback=int(fb), const=round(m.media, 5),
                                      err_n1=round(100 * abs(p - v), 3), err_const=round(100 * abs(m.media - v), 3)))
    with (salida / "e2_teselas.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    print("E2 teselas fuera del recorte central: n=%d" % len(filas))
    macro = []
    for sp in sorted({r["specimen"] for r in filas}):
        s = [r for r in filas if r["specimen"] == sp]; e = np.array([float(r["err_n1"]) for r in s]); c = np.array([float(r["err_const"]) for r in s]); f = np.array([int(r["fallback"]) for r in s])
        print("   %-12s n=%3d  N1 %.2f | control %.2f | reserva %.0f%% | error control en reserva %.2f | N1 con dos modos %.2f" % (sp, len(s), e.mean(), c.mean(), 100 * f.mean(), c[f == 1].mean() if f.sum() else float("nan"), e[f == 0].mean()))
        macro.append((e.mean(), c.mean()))
    print("   macro: N1 %.2f | control %.2f" % tuple(np.mean(macro, axis=0)))

if __name__ == "__main__":  # (importable: leer, MAGENTA)
    e1(); e2()
