# Questions for Valency (pending from Jesús: account + MCP)

Goal: for the literature to **change the agent's decisions**, not to accumulate searches. Each answer is saved, with its citation (DOI), in `agent/literature_cache.json` as `{"clave": {"nota": "...", "cita": "..."}}`. The agent's `literature` tool returns that cache. **It is not filled with made-up text.**

| key | question | decision it may change |
|---|---|---|
| bse_contrast_m7c3 | What BSE contrast do Cr-rich M7C3 eutectic carbides show relative to an austenitic or martensitic matrix in high-chromium white cast iron, and how does it vary with accelerating voltage (5/10/20 kV)? | whether or not to trust BSE at 5 kV versus 20 kV; which view to request |
| se_etch_relief | How do Nital and Vilella etching affect the SE contrast (relief, edges) of M7C3 carbides in HCCI? | whether to request SE in the Vilella-etched regions |
| secondary_carbides | What size and fraction do the secondary carbides that precipitate during destabilization (~980 °C) in HCCI have, and how are they distinguished from the eutectic ones in SEM? | suspect overestimation in the Q980_9h states |
| fraction_ranges | Typical area-fraction ranges of eutectic carbides in HCCI with ~15-30 % Cr (as-cast versus heat-treated) | plausibility of a measured fraction; abstain if it comes out absurd |
| low_kv_surface | Are there surface or contamination effects at low voltage (5 kV) that degrade phase segmentation in SEM of steels or cast irons? | abstain or request more dwell at 5 kV |
| tungsten_vs_feg | Differences in signal-to-noise ratio between a tungsten gun (e.g., TESCAN VEGA3) and a FEG at short dwell in BSE images | abstain on VEGA3 with low dwell; how much dwell to request |

Use in the evaluation: the answers are obtained **once**, before running the agent on test. `no_literature` ablation to measure whether they change decisions (for example, the abstention rate on VEGA3 or the choice of view by etchant).
