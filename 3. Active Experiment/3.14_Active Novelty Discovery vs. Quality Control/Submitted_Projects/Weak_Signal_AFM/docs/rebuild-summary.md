# Rebuild the Challenge 3.14 summary

From the repository root, use a Python 3.12 environment and run

```sh
python -m pip install -r scripts/requirements-summary.txt
python scripts/build_summary.py --rebuild-maps
```

This reruns the two scans, writes [the three-map figure](../results/summary-maps.png) and generates [the two-page PDF](summary-draft.pdf). The scripts use files in this repository, the cAFM recording bundled with mexpsimu and fonts bundled with ReportLab.

## Shorter rebuilds

- After editing [the summary](summary-draft.md), run `python scripts/build_summary.py` to reuse both checked-in figures. This path only needs ReportLab and Pillow.
- For the three maps alone, run `python scripts/summary_maps.py`. Both scans start with seed 0 and use spread sampling. A 90% loss starts at call 15. The script checks that the local run retains 36 affected readings, the fixed reference check stops at call 20 and its final fit excludes every affected reading.
- The matched-cause figure comes from [the paired trials](../experiments/README.md). Use `python experiments/figure.py` to redraw it from the saved CSV and the simulator recording.

The PDF renderer follows the draft’s Markdown layout. Keep the title and byline first, use blank lines between paragraphs, and use four-column tables. The heading “When nearby readings agree for the wrong reason” starts page two. The renderer stops if a page overflows. Review the rendered PDF after editing. The tables and captions are written in Markdown, so rerunning a benchmark does not update their numbers automatically.
