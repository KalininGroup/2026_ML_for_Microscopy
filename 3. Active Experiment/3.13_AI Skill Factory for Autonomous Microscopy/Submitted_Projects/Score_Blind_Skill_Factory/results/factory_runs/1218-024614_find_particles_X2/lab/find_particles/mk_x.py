"""make skill_x.py (env-tunable lab variant of loop4/try2) for offline sweeps"""
B = 'results/factory_runs/1218-024614_find_particles_X2/'
s = open(B + 'loop4/find_particles/try2/skill.py').read()
# 1. env-tunable constants
s = s.replace("import math\nimport time\n", "import math\nimport os\nimport time\n", 1)
s = s.replace("L_MAX_NM = 300.0", "TFC = float(os.environ.get('TFC', '2.0'))\nTFR = float(os.environ.get('TFR', '2.0'))\nFILLK = float(os.environ.get('FILLK', '0'))\nFILLPAD = float(os.environ.get('FILLPAD', '20'))\nL_MAX_NM = 300.0", 1)
s = s.replace("SLACK_PX = 1.0 ", "SLACK_PX = float(os.environ.get('SLACK', '1.0')) ", 1)
# 2. band factors
s = s.replace("""    t = 2.0 * t_nm if measured else 0.0
    sl = SLACK_PX * pxn
    asp = L / max(W, 1e-6)
""", """    sl = SLACK_PX * pxn
    asp = L / max(W, 1e-6)
    t = (TFR if asp > ROD_ASP else TFC) * t_nm if measured else 0.0
""", 1)
# 3. bounded hole fill
s = s.replace("def _disk(rad):", '''def _fill_small(mask, max_px):
    """fill only the holes of `mask` whose area is <= max_px (a hole that is larger than any wanted particle is the
    inside of a bigger structure, e.g. a closed hole rim, and must not swallow what lies inside it)."""
    bg = ~mask
    lab, n = ndi.label(bg)
    if n == 0:
        return mask
    sizes = ndi.sum(bg, lab, index=np.arange(1, n + 1))
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    ok = (sizes <= max_px)
    ok[np.clip(border[border > 0] - 1, 0, n - 1)] = False
    ids = np.nonzero(ok)[0] + 1
    return mask | np.isin(lab, ids)


def _disk(rad):''', 1)
s = s.replace("def _detect(x, px, k=None, close_fine_nm=11.7, close_coarse_nm=26.4, dark_au=-2.5, rod_asp=1.9):",
              "def _detect(x, px, k=None, close_fine_nm=11.7, close_coarse_nm=26.4, dark_au=-2.5, rod_asp=1.9, fill_nm=None):", 1)
s = s.replace("""    fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=close_fine)), iterations=1)""",
"""    if fill_nm:
        max_px = math.pi / 4.0 * (fill_nm / pxn) ** 2
        fillf = lambda mk: _fill_small(mk, max_px)
    else:
        fillf = ndi.binary_fill_holes
    fine = ndi.binary_opening(fillf(ndi.binary_closing(edge, iterations=close_fine)), iterations=1)""", 1)
s = s.replace("coarse = ndi.binary_opening(ndi.binary_fill_holes(cf), iterations=2)", "coarse = ndi.binary_opening(fillf(cf), iterations=2)", 1)
s = s.replace("def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False):", "def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False):\n    fill_nm = (FILLK * size_nm[1] + FILLPAD) if FILLK > 0 else None", 1)
s = s.replace("for det in _detect(t[\"x\"], px):", "for det in _detect(t[\"x\"], px, fill_nm=fill_nm):", 1)
open(B + 'lab/find_particles/skill_x.py', 'w').write(s)
print('ok')
