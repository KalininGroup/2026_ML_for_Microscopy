"""Fix: derive the tile step from the pixel size of the first full 1024 px tile (the 256 px flooding image reports the
same pixel size as a 512 px image in this camera model, so field = px x 256 was wrong by 2x)."""
P = "results/factory_runs/1218-024655_find_particles_X4/loop4/find_particles/try1/skill.py"
s = open(P).read()


def rep(old, new):
    global s
    assert old in s, old[:70]
    s = s.replace(old, new)


rep('''    field_nm = px256 * 256 * 1e9 if px256 else None
    if step_nm is None:
        step_nm = (2.0 / 3.0) * field_nm if field_nm else 2000.0
        if not field_nm:
            notes.append("field of view not measured; tile step 2000 nm assumed")
''', '''    step_auto = step_nm is None      # then the step is 2/3 of the field measured on the first (start) tile
    field_nm = None
''')
rep('''        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * step_nm * 1e-9, y=y0 + j * step_nm * 1e-9))
        except Exception:
            notes.append("stage move failed for tile %s" % str((i, j)))
            continue
        try:
            d, px = _grab(m, n, exposure)
        except Exception:
            notes.append("image failed for tile %s" % str((i, j)))
            continue
''', '''        if (i, j) != (0, 0) and step_nm is None:
            step_nm = 2000.0
            notes.append("start tile missing; tile step 2000 nm assumed")
        try:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + i * (step_nm or 0.0) * 1e-9,
                                                         y=y0 + j * (step_nm or 0.0) * 1e-9))
        except Exception:
            notes.append("stage move failed for tile %s" % str((i, j)))
            continue
        try:
            d, px = _grab(m, n, exposure)
        except Exception:
            notes.append("image failed for tile %s" % str((i, j)))
            continue
        if step_nm is None:
            field_nm = px * n * 1e9
            step_nm = (2.0 / 3.0) * field_nm
''')
rep('''    res["tile_step_nm"] = step_nm
    res["field_of_view_nm"] = field_nm''', '''    res["tile_step_nm"] = step_nm
    res["tile_step_from_measured_field"] = bool(step_auto and field_nm)
    res["field_of_view_nm"] = field_nm''')
rep("(pixel size x pixels of the\n  flooding image)", "(pixel size x pixels of the\n  start tile)") if "(pixel size x pixels of the\n  flooding image)" in s else None
s = s.replace("MEASURED (pixel size x pixels of the flooding image)", "MEASURED (pixel size x pixels of the start tile)")
open(P, "w").write(s)
print("ok")
