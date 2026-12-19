# Challenge 3.5: 7-Slide Walkthrough & 2-Minute Dynamic Video Script

- **Event:** Machine Learning for Microscopy Hackathon 3 (MLM3) · Challenge 3.5
- **Team & Authors:** Team Z² Probe — Kun Zhao (Team Leader; Department of Oral Rehabilitation and Regenerative Medicine) and Ziyi Wang (Department of Advanced International and Information Dentistry), Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, Okayama University, Japan
- **Title:** Dynamics Inversion and Far-Field Anchoring Govern Fast 3D Potential Energy Mapping in FM-AFM/STM
- **Resources:** Code: `https://github.com/wong-ziyi/z2probe-mic3-afm-pes` · Online Dashboard: `https://www.wong-ziyi.com/z2probe-mic3-afm-pes/` · Video (YouTube): `https://youtu.be/lS_zKaLVT5A`
- **Measured Duration:** `117.72 s` (`1:58`, under `120 s`, `244` spoken words).
- **Format:** `1920 × 1080`, `30 fps`, `-16 LUFS` narration, sentence-aligned captions (`<= 2` lines/cue, zero visual overlap). Slides 1–4 embed live motion animations generated from our MIT-licensed analytical FM-AFM/STM simulator; experimental CoPc/Au(111) metrics are reported as numbers.
- **How this video extends beyond the 2-page PDF:** Visualizes dynamic mechanisms cut for length in the 2-page summary: real-time 12.8 s 3D apex reconstruction, scanner-settling and PI-PLL lag trajectories under ODE inversion, side-by-side 256-step H1 vs. H2 sampling patterns with 90% uncertainty bands, out-of-model stress failure boundaries with the 2.44× PLL phase-residual diagnostic, and a 3-step operating rule anchored on the 2004–2025 FM-AFM literature roadmap.

---

## Slide-by-Slide Plan (Exact Measured Windows)

| Slide | Window | Dynamic Visual / Extended Content Beyond 2-Page PDF | Role in Single Storyline |
| :---: | :---: | --- | --- |
| **1** | `0:00–0:14` | Live Animation: 3D apex PES evolving across 0 to 12.8 s + bulk-apex separation curves | Central physical question & headline findings |
| **2** | `0:14–0:31` | Live Animation: 15 ms scanner settling & PI-PLL lag distorting a 50 ms approach, then restoring equilibrium via 40-substep ODE inversion | Why dynamics inversion is foundational |
| **3** | `0:31–0:51` | Live Animation: Step-by-step 256-point trajectories of Full-Depth Adaptive XY (H2) vs. Adaptive-z Operator GP (H1) with 90% uncertainty band | Origin of the apex-bulk trade-off & experimental transfer |
| **4** | `0:51–1:09` | Live Animation: Illustrative blind-to-reveal Reviewer Dashboard workflow + 5-gauge CoPc/Au(111) energy spectrum | Apex-bulk separation & p = 1 vs. bare-Au(111) gauge behavior |
| **5** | `1:09–1:26` | Out-of-model stress failure anatomy (Non-Morse 6.65 nN, bulk mismatch, GP collapse under drift + doubled z-lag) + 2.44x PLL phase-residual diagnostic + outlier surface #28 | Solution robustness & failure boundaries |
| **6** | `1:26–1:43` | FM-AFM literature roadmap (Sader-Jarvis 2004 to Wagner 2019 to active sampling 2022-2025) & practical 3-step fast FM-AFM operating rule | Originality, physical significance & lab design impact |
| **7** | `1:43–1:58` | Terminal walkthrough of make replay (< 20 s CPU), make verify-stats, online dashboard at wong-ziyi.com/z2probe-mic3-afm-pes/, and pinned upstream TipVoxel / Zenodo fetch | Open-source MIT reproducibility & zero-weight deployment |

---

## Spoken Narration Script (`244` words, `117.72 s` measured)

### Slide 1 (`0:00–0:14`)
> "Mapping a 3D potential energy surface in twelve point eight seconds poses one question: truncate height sweeps for denser sites, or preserve full depth? Dynamics inversion and far-field anchoring govern accuracy."

### Slide 2 (`0:14–0:31`)
> "Watch a fifty-millisecond approach. Fifteen-millisecond settling and phase-locked loop lag distort frequency shifts. Analytical settling and forty-substep ODE inversion restore equilibrium, cutting synthetic total error up to sixty-two percent and experimental error ten percent."

### Slide 3 (`0:31–0:51`)
> "Compare two hundred fifty-six adaptive steps. Truncating height with an operator Gaussian process cuts noisy apex error thirty-two percent across twenty surfaces, winning seventeen, while weakening bulk anchoring. Full-depth lateral adaptation cuts cobalt phthalocyanine error ten point five percent on one deterministic run."

### Slide 4 (`0:51–1:09`)
> "Our Reviewer Dashboard illustrates blind isolated evaluation and true 3D apex reveal. On cobalt phthalocyanine, apex energy depends on the bulk gauge: near zero for first-power fitting, and minus sixty-nine to seventy-five millielectronvolts after bare-gold subtraction."

### Slide 5 (`1:09–1:26`)
> "Stress tests map failure boundaries. Non-Morse forces push parametric fitting past the five-nanonewton limit on one surface, while drift and doubled lag break the Gaussian process. Under that lag, Uniform PLL phase residuals jump two point four four times."

### Slide 6 (`1:26–1:43`)
> "Extending Sader-Jarvis inversion and Wagner's PLL dynamics gives a three-step rule: invert scanner and PLL trajectories, keep full-depth far-field anchors when adapting laterally, and pair ninety-percent intervals with phase-residual monitoring."

### Slide 7 (`1:43–1:58`)
> "Our MIT toolkit requires zero model weights. Make replay evaluates five strategies and writes four 3D potential volumes on CPU in under twenty seconds, alongside our online dashboard and TipVoxel scripts."
