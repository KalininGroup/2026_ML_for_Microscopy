# 2-minute video script — Challenge 3.10 (English narration; ~300 words; target 2:05–2:25)

**Screen:** 6–7 slides or the executed notebook; speak over `figures/fig1–3.png`.

| Time | Visual | Narration |
|---|---|---|
| 0:00–0:15 | Title slide: "3.10 — SPM Tip Degradation Detection". A scan image with a red line at onset. | "An AFM tip can wear out in the middle of a scan. The image degrades: features broaden, fracture, double, or debris sticks. We detect that moment online, line by line, and reconstruct what the tip became." |
| 0:15–0:35 | Baseline numbers on screen. | "The official baseline tracks an apparent log-radius per line. On validation it catches 16 of 40 degraded scans, with 283-line mean latency, macro-F1 0.25 and radius error 12 nanometres. We asked: why is it so hard to learn from only 150 training scans?" |
| 0:35–1:05 | Key finding: simulator code + seeds → same scan (difference 0.0); "2000 synthetic scans". | "The turning point: the released manifests contain every seed needed by the official simulator. We verified that it replays the benchmark bit-exactly — zero difference — and simulates a 1024 by 1024 scan in 0.4 seconds. So we generated two thousand synthetic scans — 400 per class, six surface types, both pixel sizes — with exact onset lines, classes, per-line true radius and true surfaces. The same trick recovers true surfaces for 41 of 50 validation scans." |
| 1:05–1:35 | Pipeline diagram: features → 4 blocks. | "Everything is trained on that simulator. Detection: 158 causal per-line features — the official apparent radius, its 12 residual levels, sharpness, noise — fed to gradient-boosted trees, with probability forced to zero before line 103 as the spec guarantees. Classification: 63 anchor-aligned features with one anchor rule shared by training and deployment. Radius: a per-line regressor applied to every scan. Surface: erosion by the estimated radius." |
| 1:35–2:05 | Results table (baseline vs ours), p_deg curve with onset. | "On validation we catch 26 of 40 degraded scans instead of 16, mean latency 200 lines instead of 283, macro-F1 0.61 instead of 0.25, radius error 6.0 nanometres instead of 12. On the 150-scan train split — not used for fitting — we catch 75 of 120, macro-F1 0.585, radius 5.95 nanometres. Surface error is 3.19 nanometres on the 34 analytic validation scans." |
| 2:05–2:25 | Limitations slide + repo link. | "What we do not claim: the hidden test is unseen; surface truth covers only analytic scans; double-tip remains our weakest class — 3 valid plus one premature of ten — and four of ten differ from a clean tip by under three nanometres. A fresh-seed synthetic holdout and scan-level bootstrap intervals are in the report. Code, notebook and pipeline are public at the repository below." |

## Recording tips
- Slides: title / question / baseline / key finding / method / results / limitations + link.
- Use `submission/figures/fig1_summary_bars.png`, `fig2_pdeg_examples.png`, `fig3_reconstruction_example.png`.
- Upload to YouTube (Public or Unlisted); paste the link in the Tally form.
