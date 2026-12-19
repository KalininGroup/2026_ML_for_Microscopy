#!/usr/bin/env bash
# Run from a work folder that contains datasets/ (the three Quantum Design packages, unzipped)
# and a copy of everything in results/ (dl_*.npz packs and Colab outputs).
set -e
D=$(cd "$(dirname "$0")" && pwd)
for f in "$D"/*.py; do ln -sf "$f" .; done   # some scripts reuse others by file name
run(){ echo "== $1"; python "$1"; }
run brass_first_look.py
run step2_register.py
run step3_maps.py
run step4_figs.py
run wire_maps.py
run poly_maps.py
run summary_all.py
run figs_all.py
run task3.py
run step5_eval.py
run step6_3d.py
run step7_physics.py
run step7_fig.py
run step8_loop.py        # predict -> measure loop (needs dl_polymer.npz, dl_brass.npz)
run step9_afm_clean.py
for s in wire_ms1 wire_ms2 wire_ms3 wire_ms4 wire_ms5_extras wire_ms_fig; do run $s.py; done
run broad_build.py       # polymer broad area (new-area test); Colab notebook polymer_transfer_v6 uses its output
run broad_eval.py
run broad_soft.py
run fourd.py             # SEM-only 4D map
run fourd_fig.py
run fourd_fig_slide.py
run fourd_html.py
run fig_simple.py
run step10_3d.py         # 3D map v3
run snap3d.py
