#!/bin/zsh
# Final pad-crack evaluation (after the last pad_crack change), all configurations.
E=scratch/soi/eval5; mkdir -p $E
run() { echo "### $1 $2 $3" > $E/$4.txt; .venv/bin/python scripts/soi_peval.py $1 --seeds $2 -j 2 --cfg "$3" >> $E/$4.txt 2>&1; }
HP='"dust":1.0,"flaws":["particle","gap_particle"],"size":0.5'
run pad-crack 201-232 "{$HP,\"astig\":[0.2,0.7]}" pc_hard
run pad-crack 501-532 "{$HP,\"astig\":[0.2,0.7]}" pc_hard_b
run pad-crack 301-316 "{$HP,\"astig\":[0.7,0.7],\"opts\":{\"crack_w\":0.5,\"crack_l\":15}}" pc_min
run pad-crack 301-316 "{\"dust\":1.0,\"flaws\":[\"particle\",\"gap_particle\"],\"size\":0.35,\"astig\":[0.2,0.7],\"opts\":{\"crack_w\":0.35,\"crack_l\":12}}" pc_beyond_035
run pad-crack 321-336 "{\"dust\":1.0,\"flaws\":[\"particle\",\"gap_particle\"],\"size\":0.25,\"astig\":[0.2,0.7],\"opts\":{\"crack_w\":0.25,\"crack_l\":10}}" pc_beyond_025
run pad-crack 301-316 "{$HP,\"astig\":[0.2,0.7],\"opts\":{\"crack_w\":1.5,\"crack_l\":35,\"pad\":60,\"device_t\":15}}" pc_wide_smallpad
run pad-crack 301-316 "{$HP,\"astig\":[0.2,0.7],\"opts\":{\"pad\":90,\"crack_l\":50,\"thin\":true,\"device_t\":1.5,\"backside\":true}}" pc_bigpad_long
run pad-crack 341-356 "{$HP,\"astig\":[0.85,1.0]}" pc_astig_hi
echo "== gun fault" > $E/gunfault.txt
.venv/bin/python scripts/soi_gunfault.py pad-crack 601-604 3 2>&1 | grep "fault@" >> $E/gunfault.txt
.venv/bin/python scripts/soi_gunfault.py pad-crack 605-606 6 2>&1 | grep "fault@" >> $E/gunfault.txt
echo BATCH DONE > $E/done.txt
