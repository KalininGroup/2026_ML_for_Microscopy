# Measured full-grid coverage under mixed faults

The raster acquired one spectrum per pixel in row-major order from the top left. It used the published quality gate and novelty threshold with the same three leave-one-map-out models and 60 paired mixed-fault episodes (seeds 4134–4153 per map) as the benchmark. The simulator processed **484,500 spectroscopy calls** in total.

| Preset | Full scan calls per episode | Median calls to final coverage | Latest discovery call | Mean final regions found |
|---|---:|---:|---:|---:|
| PTO_BEPS_1d3um | 4,225 | 451 | 451 | 100.00% |
| PTO_BEPS_1d7um | 10,000 | 9,707 | 9,708 | 99.29% |
| PTO_BEPS_3um | 10,000 | 9,867 | 9,867 | 99.17% |
| All episodes | 4,225 or 10,000 | 9,707 | **9,867** | **99.48%** |

At call **9,866**, the mean fraction of reference regions found was `263/280` (93.928571%). It reached `2507/2520` (99.484127%) at call **9,867** and stayed there through the end of the scan. Finished episodes contribute their final coverage to the mean. In total, 58 of the 60 episodes found every reference region. The other two had a region without a fault-free nomination under the one-reading-per-pixel protocol.

The archived EmergeCheck replay reached the same mean coverage by call **6,139**, 3,728 calls earlier by the same latest-discovery metric. By call 200, the raster had found 16.67% of regions on average, with a discovery AUC of 0.0367 across those first 200 calls. The raster accepted 33.82 injected artifacts per episode on average across its full scan. [Extended EmergeCheck replay](../coverage-cost/results.md) · [200-call benchmark](../full-revision/results.md)

The last-discovery call is measured retrospectively. The full raster continues through the final pixel and measures exactly 4,225 or 10,000 sites per episode. Other scan orders may reach the final coverage at different calls.

The evaluator matched decisions, artifact families, and reference-region labels at all **145,699** readings shared with the archived extended replay. The output includes the [measurement protocol and aggregate results](manifest.json), [episode summaries](episodes.csv), and [compressed per-call log](calls.csv.gz).

## Reproduce with the published scoring code

Run from the repository root with the pinned project environment activated. This PowerShell example copies the published package at `6ac5187` into a temporary directory so the experiment uses the same scorer even when the working checkout has ongoing edits. The new archive is written to `results/reproduced/full-raster/`.

```powershell
$rasterTemp = Join-Path ([IO.Path]::GetTempPath()) ('raster-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($rasterTemp)
$rasterSource = Join-Path $rasterTemp 'frozen-source.zip'
git archive --format=zip --output=$rasterSource 6ac5187 micnovelty
Expand-Archive -LiteralPath $rasterSource -DestinationPath $rasterTemp
Copy-Item -LiteralPath 'scripts/raster_coverage.py' -Destination $rasterTemp
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python (Join-Path $rasterTemp 'raster_coverage.py') --workers 16 --output results/reproduced/full-raster
```
