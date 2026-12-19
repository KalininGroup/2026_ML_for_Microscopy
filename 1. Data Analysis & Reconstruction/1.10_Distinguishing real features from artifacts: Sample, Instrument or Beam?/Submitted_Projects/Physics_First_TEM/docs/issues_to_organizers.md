# Notes filed to the organizers (GitHub issues on Advanced-EM/TEM-view-hackathon-2026)

Filed on 17 Dec 2026 at the team's request. Copies are kept here for the record.

---

## Issue 1 · Challenge 05: every `bio` series changes between frames 1 and 2, in every class

Thanks for the challenge and the simulator. While building a Poisson null test (registering each frame to the logged stage move, then χ²/pixel between consecutive frames), we found one pattern that looks like a generation artifact rather than physics:

- Every `bio` series we examined (all 7 labelled dev series, in all three classes, and the unlabelled ones as per-series statistics) shows a jump between frame 1 and frame 2 (0-based). High-frequency power rises ×2-10 (spectral change 70-220 against ~1-5 for other steps), and χ² jumps to 7-15.
- After that step everything is flat again (χ² between frames 2 and 3 is ~2.7), so the specimen changes once rather than getting noisier.
- It follows the specimen (it registers with the stage moves), so it is not a detector effect.
- We cannot reproduce it with TEM-view at the pinned commit (54f8bba) using the series' metadata. Our simulated apoferritin series show no such step.

Since it appears in `sample` and `instrument` series too, it cannot be dose damage as the classes are defined. Our guess is a re-initialisation of the ice/particle field after the first acquisition, but we have not checked this. We handled it by excluding that step from all `bio` step statistics (declared in our write-up). A real focus or damage step at exactly that frame would therefore be invisible to us. It might be worth a note in the README or a fix in a future version.

---

## Issue 2 · Challenge 05: possible label leak through simple per-frame statistics

Thanks again for the challenge. While checking the data we found a possible label leak: a simple per-frame statistic, unrelated to the microscopy, separates one instrument subtype in the labelled dev series. We have not used it in any model or in our submission. To avoid giving anyone a shortcut, we prefer not to describe it publicly; we are happy to share the details privately with the organizers.

(Edited on 17 Dec 2026: the first version described the statistic; we removed the details so that nobody can exploit it.)
