"""Extracts the chemical structures of Fig. 10 of the reference article directly from the PDF vector graphics.

In the PDF each bond is a filled quadrilateral (ChemDraw-style export). These quadrilaterals are read with
`mutool draw -F trace`, turned into segments, and the graph is rebuilt: vertices = matching end points, double bond =
two close parallel segments. No connectivity is read by eye; only the identity of the text labels (R, O, OH), which
in the PDF are glyph outlines.

Usage: python scripts/p1_extraer_estructuras_pdf.py
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).parents[1]
CFG = yaml.safe_load(open(ROOT / "configs/estructuras_pdf.yaml"))
WORK = ROOT / "sims/paquete1/vector"; WORK.mkdir(parents=True, exist_ok=True)


def load_segments():
    """Segmentos (x0, y0, x1, y1, ancho) en puntos de la figura, a partir de los cuadriláteros negros."""
    xml = WORK / "trace.xml"
    subprocess.run(["mutool", "draw", "-F", "trace", "-o", str(xml), str(ROOT / CFG["pdf"]), str(CFG["pagina"])],
                   check=True, capture_output=True)
    segs, glyphs = [], []
    for m in re.finditer(r"<fill_path([^>]*)>(.*?)</fill_path>", xml.read_text(), re.S):
        if 'color="0 0 0"' not in m.group(1):
            continue
        pts = np.array([[float(a), float(b)] for a, b in re.findall(r'<(?:moveto|lineto) x="([^"]+)" y="([^"]+)"', m.group(2))])
        if "curveto" in m.group(2) or len(pts) < 4 or len(pts) > 8:
            if len(pts):
                glyphs.append(pts.mean(0))              # contornos de letra u otras formas
            continue
        # Polígono fino (4 a 8 vértices, con o sin extremos en bisel): eje principal por PCA
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - c)
        t, q = (pts - c) @ vt[0], (pts - c) @ vt[1]
        length, w = t.max() - t.min(), q.max() - q.min()
        if w < CFG["ancho_max_pt"] and length > CFG["largo_min_pt"] and length > 4 * w:
            qa, qb = q[np.isclose(t, t.min(), atol=0.15)].mean(), q[np.isclose(t, t.max(), atol=0.15)].mean()
            segs.append([*(c + t.min() * vt[0] + qa * vt[1]), *(c + t.max() * vt[0] + qb * vt[1]), w])
        else:
            glyphs.append(c)
    return np.array(segs), np.array(glyphs)


def build(segs, box):
    """Grafo de una región: devuelve nodos (xy), enlaces [(i, j, orden)] y segmentos usados."""
    x0, x1, y0, y1 = box
    mid = (segs[:, :2] + segs[:, 2:4]) / 2
    s = segs[(mid[:, 0] > x0) & (mid[:, 0] < x1) & (mid[:, 1] > y0) & (mid[:, 1] < y1)]
    n = len(s)
    d = s[:, 2:4] - s[:, :2]; L = np.linalg.norm(d, axis=1); u = d / L[:, None]
    # Pares paralelos y próximos -> doble enlace; el segmento secundario es el más corto
    secondary, partner = np.zeros(n, bool), {}
    for i in range(n):
        for j in range(i + 1, n):
            if abs(u[i] @ u[j]) < np.cos(np.deg2rad(CFG["paralelo_tol_grados"])):
                continue
            mi, mj = (s[i, :2] + s[i, 2:4]) / 2, (s[j, :2] + s[j, 2:4]) / 2
            off = mj - mi
            perp = abs(off[0] * u[i][1] - off[1] * u[i][0]); along = abs(off @ u[i])
            if CFG["doble_sep_pt"][0] <= perp <= CFG["doble_sep_pt"][1] and along < 0.5 * max(L[i], L[j]):
                short, long_ = (i, j) if L[i] < L[j] else (j, i)
                secondary[short] = True; partner[short] = long_
    main = np.where(~secondary)[0]
    ends = np.concatenate([s[main, :2], s[main, 2:4]])
    # Agrupar extremos en vértices
    lab = -np.ones(len(ends), int); nodes = []
    for k in range(len(ends)):
        if lab[k] >= 0:
            continue
        close = np.linalg.norm(ends - ends[k], axis=1) < CFG["vertice_tol_pt"]
        lab[close & (lab < 0)] = len(nodes); nodes.append(ends[close].mean(0))
    nodes = np.array(nodes); m = len(main)
    doubles = {partner[k] for k in partner}
    bonds = [(int(lab[t]), int(lab[t + m]), 2 if main[t] in doubles else 1) for t in range(m)]
    return nodes, bonds, s, secondary


def components(n, bonds):
    comp = list(range(n))
    def f(a):
        while comp[a] != a:
            comp[a] = comp[comp[a]]; a = comp[a]
        return a
    for i, j, _ in bonds:
        comp[f(i)] = f(j)
    return np.array([f(a) for a in range(n)])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rdkit import Chem

    segs, glyphs = load_segments()
    print(f"{len(segs)} segmentos de enlace, {len(glyphs)} contornos de texto u otras formas")
    out = {}
    fig, axs = plt.subplots(1, len(CFG["moleculas"]), figsize=(6 * len(CFG["moleculas"]), 7))
    for ax, (num, mc) in zip(np.atleast_1d(axs), CFG["moleculas"].items()):
        nodes, bonds, s, sec = build(segs, mc["caja_pt"])
        comp = components(len(nodes), bonds)
        seed = int(np.argmin(np.linalg.norm(nodes - np.array(mc["semilla_pt"]), axis=1)))
        keep = np.where(comp == comp[seed])[0]
        idx = {int(k): t for t, k in enumerate(keep)}
        bonds = [(idx[i], idx[j], o) for i, j, o in bonds if i in idx and j in idx]
        nodes = nodes[keep]
        deg = np.bincount(np.array([b[:2] for b in bonds]).ravel(), minlength=len(nodes))
        # Etiquetas: nodos terminales cerca de un contorno de texto
        labels = {}
        for t in np.where(deg == 1)[0]:
            if len(glyphs) and np.linalg.norm(glyphs - nodes[t], axis=1).min() < CFG["etiqueta_dist_pt"]:
                labels[int(t)] = "?"
        for t, sym in (mc.get("etiquetas") or {}).items():
            k = int(np.argmin(np.linalg.norm(nodes - np.array(sym["cerca_pt"]), axis=1)))
            labels[k] = sym["atomo"]
        rw = Chem.RWMol()
        for t in range(len(nodes)):
            sym = labels.get(t, "C")
            rw.AddAtom(Chem.Atom(0 if sym in ("R", "?") else Chem.GetPeriodicTable().GetAtomicNumber(sym)))
        for i, j, o in bonds:
            if rw.GetBondBetweenAtoms(i, j) is None:
                rw.AddBond(i, j, Chem.BondType.DOUBLE if o == 2 else Chem.BondType.SINGLE)
        mol = rw.GetMol()
        try:
            Chem.SanitizeMol(mol); smi = Chem.MolToSmiles(mol)
        except Exception as e:                       # se informa, no se oculta
            smi = f"NO SANEA: {e}"
        n_unk = sum(v == "?" for v in labels.values())
        out[num] = {"smiles": smi, "n_vertices": int(len(nodes)), "n_enlaces": len(bonds),
                    "n_dobles": sum(o == 2 for *_, o in bonds), "etiquetas_sin_identificar": n_unk}
        print(num, out[num])
        # Figura de control: lo extraído, para comparar con el recorte del artículo
        for (xa, ya, xb, yb, _), is_sec in zip(s, sec):
            ax.plot([xa, xb], [ya, yb], color="#b0b0b0" if not is_sec else "#d9534f", lw=1)
        for i, j, o in bonds:
            ax.plot(*zip(nodes[i], nodes[j]), color="#1f2328" if o == 1 else "#2f6fb0", lw=1.6 if o == 1 else 3)
        for t, xy in enumerate(nodes):
            ax.text(*xy, labels.get(t, "") if t in labels else "", color="#d9534f", fontsize=11, ha="center", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.5) if t in labels else None)
            if deg[t] == 1 and t not in labels:
                ax.plot(*xy, "o", color="#2f6fb0", ms=4)
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_title(f"Molécula {num}: azul grueso = doble; gris = trazos fuera de la molécula", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/estructuras_psj_extraidas_pdf.png", dpi=85)
    (ROOT / "results/tables/estructuras_psj_extraidas_pdf.yaml").write_text(yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=200))


if __name__ == "__main__":
    main()
