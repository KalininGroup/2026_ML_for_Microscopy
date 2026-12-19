#!/usr/bin/env bash
# Reproduce every number and figure. Put the three challenge files in data/ first:
#   3DStack13-1-exp.npy, 3DStack13-1-coord.npy (from the hackathon repo, challenge 2.2 data folder)
# Outputs: JSON in work/ (compare with results/), figures in figures/.
set -e
cd "$(dirname "$0")"; mkdir -p work figures; cd work
for f in ../src/*.py ../data/*.npy ../potentials/* ../notebooks/g22_mlip_v1.ipynb; do ln -sf "$f" .; done
cp -n ../results/g22_v1_results.json .   # MACE/CHGNet results come from Colab (notebooks/g22_mlip_v1.ipynb)
python a0_correct.py            # scale + scan distortion
python a2.py > /dev/null        # Si-C / C-C ratios
python a3.py                    # strain profile around 3-fold Si
python d1_track.py              # Si sites and moves between frames
python d2_cluster.py            # unsupervised Si classes (GMM + BIC)
python d3_dynamics.py            # class-resolved motion and transitions
python run_tersoff.py           # classical potentials (minutes)
python run_tersoff_ur.py
python run_xtb.py               # GFN2-xTB (slow, ~1 h on 2 cores)
python imaging_bias.py          # forward imaging model
python imaging_sens.py          # imaging sensitivity table
python law.py                   # interaction-law table + figure
python fig_g22.py; python fig_dyn.py; python fig_imaging.py
# Hole edges (CPU, MACE/CHGNet need: pip install mace-torch chgnet)
mkdir -p edge; for f in ../edge/*.py; do ln -sf "../$f" edge/; done
python edge/e3_edge.py 5; python edge/e3_check.py; python edge/e4_data.py
for m in Tersoff EA xTB MACE CHGNet; do python edge/e5_models.py $m; python edge/e6_removal.py $m; done
for m in xTB MACE CHGNet; do python edge/e5_models.py $m H; python edge/e6_removal.py $m H; done
python edge/e7_xsec.py; python edge/fig_edge.py; cp edge/g22_edge.png ../figures/
# Tool: images only (no supplied coordinates)
python val_atomfind.py                          # atom finder vs supplied coordinates -> val_atomfind.json
python ../tool/g22pipe.py 3DStack13-1-exp.npy --out tool_2p2   # one-call report on the 2.2 movie
# Independent data: download greedyratesv5.zip from doi:10.5281/zenodo.10626248, then
# python ../tool/validate_zenodo.py greedyratesv5.zip zenodo_out
