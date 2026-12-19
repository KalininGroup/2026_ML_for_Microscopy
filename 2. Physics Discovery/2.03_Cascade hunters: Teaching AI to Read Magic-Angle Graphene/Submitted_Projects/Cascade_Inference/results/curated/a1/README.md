# A1 aggregate evidence

The [source manifest](sources.json) maps each JSON stem to a local recorder UUID, original filename under scratch/a1, full SHA-256 and source revision. Each aggregate is byte-identical to its recorded output. The tuning export also records all seven canonical IDs, input and prediction digests, metrics, times and the locked decision. For interpretation and complete source notes see the [research report](../../../notes/a1/REPORT.md).

| Product | Interpretation | Scope |
|---|---|---|
| pilot | Every arm fits the planning limit. Accelerated scores agreed with direct Pearson. | Training 0–11 for timing and parity only, no accuracy claim |
| controls | Both fitted arms recovered all pure affine views. The joint model also recovered all combined views. Most wrong correlations increased under affine fitting. | Twelve theory sources. Four dependent, noise-free views apiece. Directed scale profile summarizes the best score over offsets at each scale for a selected theory pair and the envelope across all candidates. |
| development | Shrinkage λ = 0.001 and curvature selected by the registered tie rules. Offset alone was harmful. | Training 12–59, adaptive comparison |
| diagnostic | Curvature preserved all 24 nominal-map near hits and gained five net affected hits over A1 nominal. Its paired interval vs official crossed zero. | Training 60–107, once after lock. Per-profile denominators are 12. Only this block determines the harm screen. |
| tuning | Recommend a1/extension for independent confirmation. Weighted near gain is 17.5 percentage points over official. | Same 60 tuning maps, seven looks. No inference about paired uncertainty, independent confirmation or physical devices. |

Each arm's training record includes complete scores, paired transitions, intervals, counts of marginal errors and ambiguity diagnostics. Raw gap statistics describe maxima seen along that arm's search path. Energy, voltage and angle use meV, V and degrees. Times are seconds. Missing coverage means the predictor offers no sigmas. Local prediction and per-triple score arrays remain outside Git.
