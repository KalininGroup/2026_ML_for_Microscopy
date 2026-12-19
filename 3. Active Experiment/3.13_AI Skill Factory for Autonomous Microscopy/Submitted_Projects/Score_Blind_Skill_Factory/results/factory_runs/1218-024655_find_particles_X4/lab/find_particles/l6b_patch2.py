"""Patch loop6/try2/skill.py in place: the measured rod slopes are reported but NOT used for sizing (experiment: using
them made rods much too small), the compact halo-corrected aspect limit stays."""
DST = "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try2/skill.py"
s = open(DST).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:70])
    s = s.replace(old, new)


rep('''- Rods are NOT sized with the compact-blob halo: a thin rod is only a few pixels wide, so its thresholded width and
  length grow with under-focus differently from a 30-80 nm blob. From the same two images the elongated blobs
  (second-moment aspect > ROD_ASP in both views) are paired too, and the slopes of the second-moment width kW and
  length kL against under-focus are measured. The zero-defocus values are W0 = W - kW u and L0 = L - kL u
  (u = working under-focus), and with the second-moment factor of a rectangle (1.155) d = W0 / 1.155,
  l = L0 / 1.155. If fewer than MIN_ROD_PAIRS rod pairs exist the compact halo is used and the result says so
  ("rod_halo_measured": False, a note).
''', '''- Rods: from the same two images the elongated blobs (second-moment aspect > ROD_ASP in both views) are paired
  too, and the slopes kW, kL of their second-moment width and length against under-focus are measured and
  REPORTED ("rod_k_width_nm_per_um", "rod_k_length_nm_per_um"). They are not used for sizing: when a zero-defocus
  extrapolation of these slopes was tried, rods came out far too thin (the length slope is inflated because
  thin rods break into pieces in the shallow image, and the width of a thin rod is mostly fringe flank, which
  is not an additive halo). Rods are sized with the compact-blob halo h as an additive correction (below).
''')
rep('''    hw = hl = None
    if halo["rod_measured"] and halo["measured"]:
        hw = float(halo["kW"]) * under_work
        hl = float(halo["kL"]) * under_work
    else:
        notes.append("rod halo not measured (%d rod pairs); rods use the compact-blob halo" % halo["n_rod_pairs"])
''', '''    hw = hl = None   # rod slopes are reported only (see docstring); rods use the compact-blob halo h
    rod_hw = rod_hl = None
    if halo["rod_measured"]:
        rod_hw = float(halo["kW"]) * under_work
        rod_hl = float(halo["kL"]) * under_work
''')
rep('''           "rod_halo_measured": bool(hw is not None), "rod_pairs": int(halo["n_rod_pairs"]),
           "rod_k_width_nm_per_um": halo["kW"], "rod_k_length_nm_per_um": halo["kL"],
           "rod_halo_width_nm": hw, "rod_halo_length_nm": hl,''', '''           "rod_slopes_measured": bool(halo["rod_measured"]), "rod_pairs": int(halo["n_rod_pairs"]),
           "rod_k_width_nm_per_um": halo["kW"], "rod_k_length_nm_per_um": halo["kL"],
           "rod_slopes_used_for_sizing": False,''')
rep('''    if hw is None:
        flags.append("rod halo not measured: rods are sized with the compact-blob halo")
''', '')
open(DST, "w").write(s)
print("patched", len(s))
