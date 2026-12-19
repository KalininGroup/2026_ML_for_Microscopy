#!/bin/zsh
# Final gap-particle evaluation (all configs, final code), then a pad-crack config beyond the narrow end.
E=scratch/soi/eval3; mkdir -p $E
run() { echo "### $1 $2 $3" > $E/$4.txt; .venv/bin/python scripts/soi_peval.py $1 --seeds $2 -j 2 --cfg "$3" >> $E/$4.txt 2>&1; }
HG='"dust":1.0,"flaws":["particle","pad_crack"],"size":0.3'
run gap-particle 201-232 "{$HG,\"astig\":[0.2,0.7]}" gp_hard
run gap-particle 301-316 "{$HG,\"astig\":[0.2,0.7],\"opts\":{\"gap_particle_d\":0.3,\"finger_l\":50,\"fingers\":8,\"pitch\":12,\"finger_w\":2.5}}" gp_short
run gap-particle 301-316 "{$HG,\"astig\":[0.2,0.7],\"opts\":{\"gap_particle_d\":0.3,\"finger_l\":150,\"fingers\":14,\"finger_w\":6,\"mass_x\":260}}" gp_long
run gap-particle 301-316 "{\"dust\":1.0,\"flaws\":[\"particle\",\"pad_crack\"],\"size\":0.25,\"astig\":[0.2,0.7],\"opts\":{\"gap_particle_d\":0.25,\"gap\":0.6,\"thin\":true,\"device_t\":2}}" gp_beyond_small
run gap-particle 301-316 "{$HG,\"astig\":[0.2,0.7],\"opts\":{\"gap_particle_d\":0.7,\"gap\":3.0,\"backside\":true,\"device_t\":15}}" gp_big_back
run gap-particle 321-336 "{$HG,\"astig\":[0.7,0.7],\"opts\":{\"gap_particle_d\":1.0,\"gap\":3.0}}" gp_d1_A07
run gap-particle 321-336 "{$HG,\"astig\":[0.7,0.7],\"opts\":{\"gap_particle_d\":0.3,\"gap\":0.8,\"thin\":true,\"device_t\":3,\"mass_x\":140,\"finger_l\":40}}" gp_small_mass
run pad-crack 321-336 "{\"dust\":1.0,\"flaws\":[\"particle\",\"gap_particle\"],\"size\":0.25,\"astig\":[0.2,0.7],\"opts\":{\"crack_w\":0.25,\"crack_l\":10}}" pc_beyond_025
run gap-particle 341-356 "{$HG,\"astig\":[0.85,1.0]}" gp_astig_hi
run pad-crack 341-356 "{\"dust\":1.0,\"flaws\":[\"particle\",\"gap_particle\"],\"size\":0.5,\"astig\":[0.85,1.0]}" pc_astig_hi
run pad-crack 401-432 "{\"dust\":1.0,\"flaws\":[\"particle\",\"gap_particle\"],\"size\":0.5,\"astig\":[0.2,0.7]}" pc_hard2
echo BATCH DONE > $E/done.txt
