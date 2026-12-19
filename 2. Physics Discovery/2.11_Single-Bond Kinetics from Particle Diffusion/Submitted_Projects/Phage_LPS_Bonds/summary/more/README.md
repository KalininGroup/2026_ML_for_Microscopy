# More notebooks: the development record

The two notebooks to read are one folder up: `01_method.ipynb` (how we solved it) and `02_analyze_your_movie.ipynb`
(our model on any track file). These ones go deeper, and they run from this folder.

| Notebook | What it is |
|---|---|
| `01_development_v6.ipynb` | the main model, v6, written in code piece by piece: the data, the physics measured with the true bonds, the model and its E-step, a simulated movie in which the LPS runs out, the fit of `8PXAOX` and the answers to the challenge |
| `02_inference_v6.ipynb` | one test movie, `MNDTDJ`, from its positions to the answer we submit, checked against the saved v6 answer; its output is in `inference_output_v6/` |
| `01_development_v5.ipynb` | the same walk through the earlier model, v5 |
| `05_interactive.ipynb` | the two solutions to explore by hand: the viewer of v6, the track explorer of the second solution, and figures with menus and sliders (open it in Jupyter or VS Code: the GitHub preview does not draw them) |
| `es/` | Spanish copies of the development and inference notebooks |

`05_interactive.ipynb` is written by `../scripts/build_interactive.py`: edit the script, not the notebook. It needs
`plotly` and `ipywidgets` (in `requirements.txt`).
