# Which decisions changed after a literature search?

I used Valency MCP Bond to look for earlier SEM autofocus methods, ways to judge image sharpness and evidence about calibration across microscopes. The logs preserve the queries, ranking and links. The controller runs without a literature service.

### Can a search reach the wrong peak?

[Query V5](literature/All-searches.json) returned [Evaluating sharpness functions for automated scanning electron microscopy](https://doi.org/10.1111/j.1365-2818.2010.03383.x) first and [Metrics for focusing in extremely noisy scanning electron microscopy condition](https://pubmed.ncbi.nlm.nih.gov/15283247/) fourth. This motivated a separate check of the image objective. I ranked the expert setting against every recorded setting in each volume before interpreting a search failure.

The expert setting ranked first in 34 of 40 volumes with the original gradient score and 40 of 40 with the four-scale score. See [the rankings](literature/recheck.csv), rows gradient and scale. The project selected the score after inspecting these volumes. That is a development check. It cannot establish how the score will perform on new data. The controller can still fail if a local peak prevents it from observing the global maximum. In the released controller, the Fourier score guides local search and the multiscale score can justify a final paid return.

### Is there prior art for the controller?

[The first two searches](literature/First-searches.json) and queries V4 and V6 identified [DeepFocus](https://doi.org/10.1038/s41467-024-45042-3) and [a hybrid of gradient ascent and a learned model](https://doi.org/10.1111/jmi.12419). Paired defocus and neural corrections followed by search have precedents. The narrower question was whether **which jumps we accept** matters after fixing how many and how large. That led to the [matched experiment](agreement/Protocol.md). The search did not supply the agreement rule.

### Does the directional feature need calibration?

[The calibration query](literature/Calibration.json) again ranked DeepFocus first. The article discusses recalibration for new operating conditions. I used the [independent dataset](https://zenodo.org/records/8416524) to separate directional information from the orientation of the controls. I had already measured the unmodified map's failure before this latest query. The follow-up question prompted by this call was how much reference information an alignment requires.

In the resulting [calibration series check](external/calibration_cost.json), each of the 22 eligible training series took a turn as the evaluation group. When fitting on one of the other series, 15.6% of fit and evaluation combinations had a negative mean direction cosine. With two series it was 1.77%. With four series it was about 0.005%. Series contain different numbers and directions of known offsets. These fractions describe repeated subsets of a small archive. They do not predict the risk on a new instrument.

| Calibration series | Mean labelled settings | Mean cosine on the omitted series | Worst series mean |
|---:|---:|---:|---:|
| 1 | 2.5 | 0.599 | 0.363 |
| 2 | 5.0 | 0.884 | 0.536 |
| 4 | 10.0 | 0.926 | 0.568 |
| 8 | 20.0 | 0.930 | 0.571 |
| 16 | 40.0 | 0.932 | 0.572 |
| 21 | 52.5 | 0.933 | 0.573 |

The [script](external/calibration_cost.py) enumerates all subsets up to 2,000 per held series and otherwise draws 2,000 subsets with seed 325. I did not use the test archive for this analysis. This is a retrospective check. No minimum number of reference images has been established.

### Is the number of images the entire explanation?

I kept the number of calibration images fixed and tested two ways to choose the directions. The mean direction cosine rose from 0.654 to 0.875 with widely separated directions. The advantage disappeared once the other calibration series supplied the axis convention. [The derivation and controls](external/Geometry.md) explain the narrower conclusion. This follow-up was prompted by the calibration analysis. The literature search did not predict these numbers.

### Replay the search and checks

From the project root, run `python -I -B literature.py` for the offline audit. It checks the stored citations and recomputes the 34/40 and 40/40 rankings. To repeat the local calibration analysis, run `python -I -B analysis/external/calibration_cost.py DATA_FOLDER new-cost` with archive 0 in DATA_FOLDER.

For a fresh search, use a connected Valency client to call `semantic_search_papers` with the arguments in [Calibration.json](literature/Calibration.json). The archived query ran on the Valency MCP endpoint. The results can change over time.

An optional Python route uses the [official MCP SDK](https://github.com/modelcontextprotocol/python-sdk) and [Valency direct API instructions](https://docs.valency.io/guides/api/). In a personal environment with `mcp==1.30.0` and `VALENCY_TOKEN` set, run `python -I -B literature.py --live`. This contacts the server only on request. The script sends a public search query and prints citations. It leaves the experiment and saved evidence untouched. The Python transport was tested against a simulated HTTP exchange. The separate authenticated live check used a connected client.
