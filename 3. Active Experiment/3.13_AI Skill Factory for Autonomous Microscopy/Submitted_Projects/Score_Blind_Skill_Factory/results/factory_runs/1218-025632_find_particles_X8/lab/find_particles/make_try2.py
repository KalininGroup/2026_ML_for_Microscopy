"""Build loop4/try2/skill.py from loop4/try1/skill.py with documentation / report fixes and per-cut counters."""
BASE = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
s = open(BASE + "loop4/find_particles/try1/skill.py").read()


def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, old[:60]
    s = s.replace(old, new, count)


sub('"""find_particles v9 (v8 + restore report, no defocus scan)', '"""find_particles v10 (v9 + per-cut counters, aperture size readback, corrected limits text)')
sub("This is reported in the return value (`objective_aperture_um`, `aperture_state_restored`).",
    "This is reported in the return value (`objective_aperture_um`, `restore.aperture_state`, `restore.aperture_size_um_*`).")
old_start = s.index("* Known limit (measured with the truth, development only)")
old_end = s.index("* Tried and rejected in v9")
new_limit = '''* Known limit (development only, measured with the truth on the survey frame the skill takes; the skill itself cannot
  measure it). With the objective aperture a particle is only dark if it scatters enough outside the aperture. Seed 413
  (round MgO cubes 40-120 nm): 70 of 165 wanted particles (42 %) have no blob of the wanted size at all (median peak
  darkness at their position 2.3 sigma); seed 209 (round 20-60 nm): 139 of 414 (34 %). The blobs that exist hold 95 and
  277 true particles, so even a perfect selection of the visible blobs caps recall at 58 % and 67 %. The selection itself is
  at a sharp optimum for the cut family used below: on the same saved frames, relaxing the rho multiplier from 0.86 to 0.75
  and the aspect margin from +0.05 to +0.10 moves seed 413 from F1 0.516 to 0.538 but seed 209 from 0.587 to 0.518
  (precision 0.83 -> 0.54), so the constants are left alone. A pass needs a second contrast for the invisible particles (for
  example Fresnel contrast at a defocus step with the aperture out, which has to be validated on frames of equal order and
  history); this is not solved here and no number from it is used by the skill.

'''
s = s[:old_start] + new_limit + s[old_end:]
sub("Neglected on purpose:", "Per-cut counters (`detector.cut_counts`: blobs of the size window removed by depth, edge sharpness, aspect) and the\nnull table are returned so that a later try can see where blobs are lost.\n\nNeglected on purpose:")

# per-cut counters in _detect
sub('''                    low = max(0.5 * cut, hi_sig)
                    inf["depth_low"] = round(low, 1)
                    out = [o_ for o_ in everything if o_[4] >= low and o_[5] >= rho_cut and o_[3] <= asp_cut]''',
    '''                    low = max(0.5 * cut, hi_sig)
                    inf["depth_low"] = round(low, 1)
                    inf["cut_counts"] = {"window_blobs": len(everything),
                                         "too_shallow": int(sum(1 for o_ in everything if o_[4] < low)),
                                         "low_edge_sharpness": int(sum(1 for o_ in everything if o_[5] < rho_cut)),
                                         "aspect_too_high": int(sum(1 for o_ in everything if o_[3] > asp_cut))}
                    out = [o_ for o_ in everything if o_[4] >= low and o_[5] >= rho_cut and o_[3] <= asp_cut]''')

# aperture size readback
sub('''                try:
                    ap0 = mech.aperture
                except Exception:
                    ap0 = None
                mech.insert()''',
    '''                try:
                    ap0 = mech.aperture
                except Exception:
                    ap0 = None
                try:
                    restore["aperture_size_um_before"] = float(ap0.diameter)
                except Exception:
                    restore["aperture_size_um_before"] = None
                    restore["aperture_size_note"] = "selected size before the insert was not readable; the object read before the insert is set back, the size after is reported"
                mech.insert()''')
sub('''                if ap0 is not None:
                    try:
                        mech.aperture = ap0
                    except Exception:
                        pass
                mech.retract()''',
    '''                if ap0 is not None:
                    try:
                        mech.aperture = ap0
                    except Exception:
                        pass
                try:
                    restore["aperture_size_um_after"] = float(mech.aperture.diameter)
                except Exception:
                    restore["aperture_size_um_after"] = None
                mech.retract()''')
open(BASE + "loop4/find_particles/try2/skill.py", "w").write(s)
print("written", len(s))
