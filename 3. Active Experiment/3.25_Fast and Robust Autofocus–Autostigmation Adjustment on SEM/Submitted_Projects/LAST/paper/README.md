# Research Paper

[LAST-paper.pdf](LAST-paper.pdf) is the research paper for LAST. It was submitted on December 17, 2026 and revised on December 18, 2026. The revision changes the exposition, context, references and disclosure. The model, evaluation protocol, evidence and results are unchanged.

## Build

The compiled figures are in `figures/`, so the paper builds without the raw data.

```sh
cd paper
latexmk -pdf -interaction=nonstopmode main.tex
```

Tectonic works as well: `tectonic main.tex`.

`make_figures.py` and `figures/data-provenance.json` record how the figures were made. Regenerating the figures needs the original research inputs listed in the provenance file, separately from compiling the paper.
