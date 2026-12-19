#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
FIT=${FIT_DEVICES:-$ONE}
python -u families/fresh.py --solutions interlaced --out family_maps
python families/check_samples.py --root shifts --maps family_maps --out family_stats/source.json
python -u families/physical.py --maps family_maps --out family_fits --previous shifts --prediction shiftpred --devices "$D"
python -u families/launch.py --root shifts --out family_networks --devices "$FIT"
python -u families/infer.py --maps family_maps --root shifts --nets family_networks --complete models --out family_logits --prediction shiftpred --check family_stats/source.json --device "$ONE"
python -u families/score.py --logits family_logits --physical family_fits --previous shiftpred --out family_stats
python families/statistics_family.py family_stats
