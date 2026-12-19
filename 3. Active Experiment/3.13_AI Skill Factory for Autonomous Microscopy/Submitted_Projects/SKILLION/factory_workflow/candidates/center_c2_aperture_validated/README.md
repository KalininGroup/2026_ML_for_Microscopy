# center_c2_aperture — validated (16 Dec 17:40)

Validation rule: >= 9/10 on the chained bench (`--chain-start`, seeds 1000–1009). No LLM, no network, no `twin.*`.

| Seeds | Success | Mean time | Score |
|---|---|---|---|
| 1000–1009 (chain start) | **10/10** | 19.6 s | 0.939 |

Final C2 error 0.0002–0.0021 (tolerance 0.01). Not yet compared with the `skills/` version on the same seeds at the
same time (team rule 4): that comparison decides whether it replaces `skills/center_c2_aperture.py`.
