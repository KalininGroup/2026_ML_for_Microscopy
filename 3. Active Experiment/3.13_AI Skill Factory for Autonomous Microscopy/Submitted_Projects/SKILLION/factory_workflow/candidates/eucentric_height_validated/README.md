# eucentric_height — validated (16 Dec 18:05)

Beam-tilt focusing with stage Z, self-checking two-lens measurement. Calls the validated C2 centring first
(`kit_centre_c2`, bundled). No LLM, no network, no `twin.*`.

| Seeds | Success | Mean time | Score |
|---|---|---|---|
| 1000–1009 (chain start) | **10/10** | 41.5 s | 0.879 |

Final error within 50 nm on 9 seeds, 370 nm on seed 1008 (tolerance 500 nm).
Known side effect: when a measurement is invalid it relocates x/y by 2 um (bad for find_particles; not seen on the
find bench seeds). Not yet compared with `skills/` on the same seeds at the same time (team rule 4).
