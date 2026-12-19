#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
T="$P/transfer"
mkdir -p "$T" "$P/display"
# These controls use the original converged CPU spectra.
for target in null midpoints; do
    python study/transfer.py --root "$P" --offgrid offgrid --out "$T" --task "$target" --devices "$D"
    python study/registered_eval.py --root "$P" --dev "$P/align_dev" --out "$P/align" --offgrid offgrid --transfer "$T" --tasks "$target" --devices "$D"
done
options=(--offgrid offgrid --devices "$D")
python study/noiseless.py "${options[@]}" --out "$T/noiseless.json"
python study/verify_noiseless.py "${options[@]}" --check "$T/noiseless.json" --out "$T/noiseless_double.json"
python study/crop_scan.py "${options[@]}" --check "$T/noiseless_double.json" --out "$T/crops.json"
python study/matched_crops.py "${options[@]}" --check "$T/crops.json" --out "$T/matched_crops.json"
python study/window_data.py "${options[@]}" --summary "$T/matched_crops.json" --output "$T/matched_windows.json" --display "$P/display"
python demo/build.py --root "$P" --display "$P/display" --out work/explore.html
python study/tiles.py --offgrid offgrid --source "$T/matched_windows.json" --out "$T/tiles" --devices "$D"
python study/tile_score.py "$T/tiles" --verify
mkdir -p "$T/recount"
cp results/pairs/windows.json "$T/recount/windows.json"
for spectrum in qmc ipt104 ipt105 ipt106; do
    python study/crop_frozen.py "$PWD" "$spectrum" "$T/recount/second.jsonl"
done
python study/recount.py "$T/recount" --source "$T/matched_windows.json"
