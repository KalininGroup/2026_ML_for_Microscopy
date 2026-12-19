base = "results/factory_runs/1218-022526_find_particles_E/"
s = open(base + "loop2/find_particles/try2/skill.py").read()
a = s.index("def run(microscope")
b = s.index("def _analyse(")
new_run = '''def _get(f, default=None):
    try:
        return f()
    except Exception:
        return default


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), step_nm=2000.0, n=1024, exposure=4.0,
        defocus_um=-3.0, mag=20000, debug=False):
    m = microscope
    t0 = time.time()
    p0 = m.specimen.stage.position
    x0, y0 = p0.x, p0.y
    # settings that are changed here are read first and restored at the end (also after an error)
    mag0 = _get(lambda: m.optics.magnification.value)
    int0 = _get(lambda: m.optics.intensity)
    def0 = _get(lambda: m.optics.focusing.tem.defocus)
    restored = {}
    try:
        try:
            mags = list(m.optics.magnification.available_values)
            m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
        except Exception:
            pass
        try:
            m.optics.focusing.tem.defocus = defocus_um * 1e-6
        except Exception:
            pass
        # spread the beam so that the whole field is lit
        try:
            d, px = _grab(m, 256, 0.05)
            lit = (d > 0.3 * np.percentile(d, 99)).mean()
            if lit < 0.97:
                for it in (0.6, 0.65, 0.55, 0.7, 0.3):
                    m.optics.intensity = it
                    d, px = _grab(m, 256, 0.05)
                    if (d > 0.3 * np.percentile(d, 99)).mean() > 0.97:
                        break
        except Exception:
            pass

        # 3 x 3 raster as a spiral: every step is a pure stage-x or pure stage-y move, so the image displacement
        # of each step gives the exact direction of that stage axis on the camera (the travel length is not exact)
        grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        tiles = []
        px = None
        for (i, j) in grid:
            try:
                m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
                d, px = _grab(m, n, exposure)
            except Exception:
                continue
            tiles.append(dict(ij=(i, j), x=_prep(d)))
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0))
        except Exception:
            pass
        if not tiles or px is None:
            res = {"positions_nm": [], "n_tiles": len(tiles), "error": "no image could be acquired"}
        else:
            res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)
    finally:
        # defocus was set on purpose (phase contrast), intensity and magnification were adjusted: put them back
        if def0 is not None:
            try:
                m.optics.focusing.tem.defocus = def0
                restored["defocus"] = True
            except Exception:
                restored["defocus"] = False
        if int0 is not None:
            try:
                m.optics.intensity = int0
                restored["intensity"] = True
            except Exception:
                restored["intensity"] = False
        if mag0 is not None:
            try:
                m.optics.magnification.value = mag0
                restored["magnification"] = True
            except Exception:
                restored["magnification"] = False
    res["restored"] = restored
    res["seconds"] = time.time() - t0
    if debug:
        res["tiles"] = [(t["ij"], t["x"].astype(np.float32)) for t in tiles]
        res["px"] = px; res["x0y0"] = (x0, y0)
    return res


'''
s = s[:a] + new_run + s[b:]
s = s.replace("  Limitation: the readback", "- Defocus, intensity and magnification are restored at the end (finally block).\n  Limitation: the readback", 1)
open(base + "loop2/find_particles/try3/skill.py", "w").write(s)
