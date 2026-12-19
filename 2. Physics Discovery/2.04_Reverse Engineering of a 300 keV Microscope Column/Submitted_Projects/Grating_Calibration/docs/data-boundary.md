# Data boundary and provenance

| Object | Data used | Purpose |
|---|---|---|
| Unknown practice service | Documented controls, camera acquire, public acquisition count; optional documented job info | Measurements and correct job labeling |
| Public design | YAML nominal geometry, allowed parameter names, published prior widths, default control design | Own forward model and normalization |
| Our own nominal/perturbed model | Its own observables and renders after explicitly setting known parameters | Predictions and camera-versus-chief error calibration |
| Official scorer | Aggregate total/accuracy/interval, once per already-frozen candidate | Final public-practice evaluation only |

The network facade rejects truth and any unlisted method before transmission. The smoke test intentionally attempts forbidden method names only against that facade and records rejection; those requests never reach the server. The unknown-service path does not construct an in-process unknown oracle, inspect server fields, read its filesystem or reset its random generator.

The exact transferred legacy baseline collectors contain unused local main functions for provenance. The new collector imports only centroid_mm and angle90 from them, then collects all actual images using the official client. The fitter's NominalModel is our separate known public model; its base/public_nominal are not actual-instance hidden state. prior_sigma is a public normalization utility; importing it does not call scoring.

Only public practice job labels supplied by the harness (or documented info) identify outputs. No private seed or hidden parameter value is inferred by metadata access. No closed leaderboard, real microscope, biological sample, paid API, external message, submission or publication is involved.

The source-only deliverable excludes upstream trees, camera data, known-model calibration inputs, raw scorer rows, credentials, signed transfer URLs, machine-specific paths and user files. A separate research evidence archive may contain safe camera-derived features, frozen estimates and aggregate scores; these are not true hidden parameters.
