p = 'results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/l7_mk.py'
s = open(p).read()


def rep(a, b):
    global s
    assert a in s, a[:60]
    s = s.replace(a, b, 1)


rep("rep('def _detect(d, px, lo, hi, asp, stats, flat=None):', 'def _detect(d, px, lo, hi, asp, stats, flat=None, resolved=False):')",
    "rep('def _detect(d, px, lo, hi, asp, stats, flat=None):', 'def _detect(d, px, lo, hi, asp, stats, flat=None, resolved=False, fringe_nm=0.0):')")
rep('''                    dh = (1.5 * (fw / ROD_WIDTH_FACTOR) ** 2 * fl) ** (1.0 / 3.0)
                    deq = dh
                    ae = fl / max(fw / ROD_WIDTH_FACTOR, 1e-6)
''', '''                    # the dark core of a defocused rod is narrower than its body by about one Fresnel fringe width
                    wd = fw / ROD_WIDTH_FACTOR + fringe_nm
                    dh = (1.5 * wd * wd * fl) ** (1.0 / 3.0)
                    deq = dh
                    ae = fl / max(wd, 1e-6)
                    if ae < 0.8 * asp[0]:
                        continue                                 # the refined profiles are not elongated enough
''')
rep('flat=fl, resolved=resolved))', 'flat=fl, resolved=resolved, fringe_nm=fringe_nm))')
rep('''        prof_ok = prof_fail = 0''', '''        fringe_nm = math.sqrt(_wavelength_nm(kv) * uf_nm)        # Fresnel fringe width at the working defocus (nm)
        log["fringe_width_nm"] = round(fringe_nm, 2)
        prof_ok = prof_fail = 0''')
open(p, 'w').write(s)
print("patched")
