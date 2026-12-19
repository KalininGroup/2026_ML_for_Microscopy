# report_source/ — editable source of docs/Final_Report.pdf

This folder regenerates the 2-page research brief (PDF) from the compact data shipped here.

## Rebuild

```bash
python make_fig1_method.py          # figures/fig1_method.png
python make_fig2_hero.py            # figures/fig2_hero_val029.png
python make_fig3_results.py         # figures/fig3_results.png  (reads data/official_results.json)
python make_fig4_recon_failure.py   # figures/fig4_recon_failure.png
python build_report.py              # report.html -> Final_Report.pdf (headless Chromium)
python verify_report.py             # checks pages, word count, glyphs and every displayed number
```

Requirements: Python 3.12 with NumPy, Matplotlib and PyMuPDF (`fitz`), plus a Chromium/Chrome
binary. Edit the `CHROME` constant in `build_report.py` if Chromium is installed elsewhere.
`build_report.py` also copies the PDF to `../Final_Report.pdf` when that delivery folder exists
(and skips the copy otherwise).

## Files

| file | purpose |
|---|---|
| `report_template.html`, `report.css` | copy and layout of the two pages (US Letter, 0.50/0.58/0.44/0.58 in margins) |
| `style.py` | shared palette and Matplotlib style for the four figures |
| `make_fig1_method.py` | method figure; equations typeset with Matplotlib mathtext (STIX) |
| `make_fig2_hero.py` | hero figure: `val_029` trace rows, row mean and `p_deg(y)` |
| `make_fig3_results.py` | headline gains and the corrected five-class F1 chart; reads `val.f1_by_class` and `val.per_class` from `data/official_results.json` and asserts them against the confusion matrix |
| `make_fig4_recon_failure.py` | radius `val_021`, surface `val_040`, clean false alarms `val_001` / `val_024` |
| `data/official_results.json` | exact copy (same MD5) of `reports/v7_2_official_results.json`, the official scoring JSON |
| `data/report_data.json` | per-scan aggregates recomputed with the organizers' `metrics.py` from the frozen val runs (baseline, earlier v6, FastStep-Fusion) |
| `data/examples_small.npz`, `data/figure_facts.json` | compact arrays and asserted derived facts used by the figures |
| `prepare_data.py` | rebuilds the data files from the frozen run outputs; needs the local `work/afm_3.10` tree, not needed for a figure/PDF rebuild |

The figures embedded in `docs/Final_Report.pdf` are `figures/fig1_method.png`,
`figures/fig2_hero_val029.png`, `figures/fig3_results.png` and `figures/fig4_recon_failure.png`
(links in `../figures/` point at the same images under their repository names).
