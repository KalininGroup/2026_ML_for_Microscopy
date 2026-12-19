#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
for step in measured controls summarize; do
    python -u reflection/mirror.py --devices "$D" --out reflection_holdout --stage "$step"
done
python reflection/contrast_reflection.py reflection_holdout --verify
python reflection/ambiguous.py --out reflection_holdout/ambiguity.json --devices "$D"
