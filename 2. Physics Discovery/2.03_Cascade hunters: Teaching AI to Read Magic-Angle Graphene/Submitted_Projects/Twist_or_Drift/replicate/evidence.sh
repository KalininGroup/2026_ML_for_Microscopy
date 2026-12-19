#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
python -u evidence/score.py --out allocation --devices "$D" --pilot
python -u evidence/score.py --out allocation --devices "$D" --reference results/real/blind_fit.json
python evidence/allocation.py allocation --verify
python -u evidence/stripe.py --devices "$D" --out stripes --pilot
python -u evidence/stripe.py --devices "$D" --out stripes --reference allocation
python evidence/stripe_stats.py stripes --verify
