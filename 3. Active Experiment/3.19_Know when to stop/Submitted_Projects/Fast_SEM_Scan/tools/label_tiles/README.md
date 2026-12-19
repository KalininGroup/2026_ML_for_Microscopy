# Carbide labelling page (P3 human benchmark)

## For the person labelling

1. Save `index.html` to your computer and open it in Chrome, Edge or Firefox. It works offline; nothing to install.
2. Read the instructions at the top of the page, type your name, then label the tiles in order (T01, T02, ...): at least 6 of the 12, about 10 minutes each. Tick **Tile done** (or press **Done → next tile**) after each one. Work autosaves in that browser, so a refresh loses nothing. Keep to the same browser and don't clear its data until you have exported.
3. Press **Export labels** and email the downloaded `carbide_labels_<name>_<date>.json` file back.

## For whoever collects the files

```
.venv/Scripts/python.exe scripts/compare_labels.py carbide_labels_A.json carbide_labels_B.json
```

This writes `results/human_benchmark/summary.md` and `comparisons.csv`, covering person vs person, person vs official mask and model vs official mask on the same tiles.

- Rebuild the page: `.venv/Scripts/python.exe scripts/make_label_tiles.py` (writes `index.html` and `tiles/` from `template.html`; send only `index.html`).
- Self-test with no human (fake exports, temp output only): `.venv/Scripts/python.exe tools/label_tiles/test_label_tiles.py`
