# tem_autofocus v9b — validated (16 Dec 23:10)

v9b = v9 (`../tem_autofocus_v9/`) + beam pre-centring before C2 (`kit_beam_precentre`: intensity ladder 0.36 -> 0.48
with re-centring). The two v9 failures on seeds 1000/1008 were C2 timeouts at 8300x with the beam off the frame edge;
v9b fixes them (C2 125 s -> 37 s on the reproduction). Prerequisites C2 -> eucentric -> autofocus are bundled.
No LLM, no network, no `twin.*`.

| Seeds | Success | Mean time | Score |
|---|---|---|---|
| 1000–1009 (chain start) | **10/10** | 83.0 s | 0.783 |
| 2000–2009 (never used for tuning, v9) | 10/10 | 80.9 s | 0.788 |

Seed 1003 stays close to the limit (+47/+49 nm, tolerance 50 nm). Not yet compared with `skills/` at the same time
(team rule 4); the `skills/` version fails under the chain start (lens at its stop on seeds 6 and 8).
