#!/usr/bin/env bash
# Challenge 1.4 - constrained molecular structure assignment.
# CPU only, about 6 minutes on 3 cores.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3

Z=data/zenodo
N=data/nc
A=data/afm

if [ ! -f "$Z/Murchison_combined_formulas_final.csv" ]; then
  cat <<'MSG'
Data missing. Fetch from Zenodo record 10.5281/zenodo.18891055 (CC BY 4.0):

  mkdir -p data/zenodo && cd data/zenodo
  for f in ReadMe.md Murchison_combined_formulas_final.csv \
           AguasZarcas_combined_formulas_final.csv \
           Formulas-CnHnNnOn-DBE-Acetone.txt \
           Formulas-CnHnNnOn-DBE-Chloroform.txt ; do
    curl -sSL -o "$f" "https://zenodo.org/records/18891055/files/$f?download=1"
  done
  cd ../.. && mkdir -p data/raw && cd data/raw
  curl -sSL -o maps.zip \
    "https://zenodo.org/records/18891055/files/MurchisonAcetonHRAFMMaps.zip?download=1"
  unzip -q -o -d ../nc  maps.zip "*McBSP-FreqX1.nc" "*MixmIn-0mITunnel.nc"
  unzip -q -o -d ../afm maps.zip "*.png"

Some networks receive HTTP 403 from Zenodo; fetch from a host that does not.
MSG
  exit 1
fi

echo "== 1/5 DBE convention diagnostic"
python -I src/01_dbe_convention.py
echo "== 2/5 frozen control battery (must pass before real data)"
python -I src/02_controls.py
echo "== 3/5 automated extraction on the measured maps"
python -I src/03_real_images.py
echo "== 4/5 threshold-stability sweep and constrained assignment"
python -I src/04_stability_and_assign.py
echo "== 5/5 figures"
python -I src/05_figures.py
python -I src/06_deck_figures.py
python -I src/07_list_overlap.py
echo
echo "Done. Numbers in results/, figures in figures/."
