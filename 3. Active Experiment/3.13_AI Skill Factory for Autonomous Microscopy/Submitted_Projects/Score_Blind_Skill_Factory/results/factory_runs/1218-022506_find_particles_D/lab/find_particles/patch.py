R = "<repo>/results/factory_runs/1218-022506_find_particles_D/"
s = open(R + "loop1/find_particles/try0/skill.py").read()

def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)

rep('RULE = dict(rod_asp=1.6, f_au=0.48, f_round=0.72, au_dark=-1.5, au_max=36.0, f_rodk=0.9, l_max=300.0)',
    '# Diagnosed on the twin: the fringe-inflated area-equivalent diameter, scaled by the old factors, came out ~10 %\n'
    '# (cubes 0.89-0.90, rods 0.93, spheres 0.94) below the true size, which pushes wanted particles under the lower\n'
    '# window edge. The factors are divided by these measured bias ratios.\n'
    'RULE = dict(rod_asp=1.6, f_au=0.51, f_round=0.80, au_dark=-1.5, au_max=36.0, f_rodk=0.97, l_max=300.0)')

rep('''    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    except Exception:
        pass
''', '''    try:
        mags = list(m.optics.magnification.available_values)
        want = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
        if abs(float(m.optics.magnification.value) - float(want.nominal)) > 1e-6 * float(want.nominal):
            m.optics.magnification.value = want
    except Exception:
        pass
''')

rep('''    for (i, j) in grid:
        try:
            m.specimen.stage.absolute_move(''', '''    for (i, j) in grid:
        try:
            if (i, j) == (0, 0):
                # the first tile is the start view itself: no move, so no stage-calibration error enters the frame
                raise StopIteration
            m.specimen.stage.absolute_move(''')
rep('''        except Exception:
            continue
        d, px = _grab(m, n, exposure)''', '''        except StopIteration:
            pass
        except Exception:
            continue
        d, px = _grab(m, n, exposure)''')
open(R + "loop1/find_particles/try3/skill.py", "w").write(s)
