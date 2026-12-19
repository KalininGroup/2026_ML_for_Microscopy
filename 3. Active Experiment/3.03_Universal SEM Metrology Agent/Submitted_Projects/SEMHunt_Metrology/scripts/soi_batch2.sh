#!/bin/zsh
# Usage: soi_batch2.sh outfile  (runs the list below, one soi_peval at a time, -j 2)
E=scratch/soi/eval2; mkdir -p $E
run() { echo "### $1 $2 $3" > $E/$4.txt; .venv/bin/python scripts/soi_peval.py $1 --seeds $2 -j 2 --cfg "$3" >> $E/$4.txt 2>&1; }
HG='"dust":1.0,"flaws":["particle","pad_crack"],"size":0.3'
HP='"dust":1.0,"flaws":["particle","gap_particle"],"size":0.5'
run gap-particle 201-232 "{$HG,\"astig\":[0.2,0.7]}" gp_hard
run pad-crack 201-232 "{$HP,\"astig\":[0.2,0.7]}" pc_hard
run gap-particle 301-316 "{$HG,\"astig\":[0.2,0.7],\"opts\":{\"gap_particle_d\":0.3,\"finger_l\":50,\"fingers\":8,\"pitch\":12,\"finger_w\":2.5}}" gp_short
run gap-particle 301-316 "{$HG,\"astig\":[0.2,0.7],\"opts\":{\"gap_particle_d\":0.3,\"finger_l\":150,\"fingers\":14,\"finger_w\":6,\"mass_x\":260}}" gp_long
run pad-crack 301-316 "{$HP,\"astig\":[0.7,0.7],\"opts\":{\"crack_w\":0.5,\"crack_l\":15}}" pc_min
run pad-crack 301-316 "{\"dust\":1.0,\"flaws\":[\"particle\",\"gap_particle\"],\"size\":0.35,\"astig\":[0.2,0.7],\"opts\":{\"crack_w\":0.35,\"crack_l\":12}}" pc_beyond_narrow
run pad-crack 301-316 "{$HP,\"astig\":[0.2,0.7],\"opts\":{\"crack_w\":1.5,\"crack_l\":35,\"pad\":60,\"device_t\":15}}" pc_wide_smallpad
run pad-crack 301-316 "{$HP,\"astig\":[0.2,0.7],\"opts\":{\"pad\":90,\"crack_l\":50,\"thin\":true,\"device_t\":1.5,\"backside\":true}}" pc_bigpad_long
run gap-particle 301-316 "{\"dust\":1.0,\"flaws\":[\"particle\",\"pad_crack\"],\"size\":0.25,\"astig\":[0.2,0.7],\"opts\":{\"gap_particle_d\":0.25,\"gap\":0.6,\"thin\":true,\"device_t\":2}}" gp_beyond_small
run gap-particle 301-316 "{$HG,\"astig\":[0.2,0.7],\"opts\":{\"gap_particle_d\":0.7,\"gap\":3.0,\"backside\":true,\"device_t\":15}}" gp_big_back
echo BATCH DONE > $E/done.txt
