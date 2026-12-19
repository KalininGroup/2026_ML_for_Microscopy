# Two-minute video script

Challenge 3.10, SPM Tip Degradation Detection. About 280 spoken words, which is two minutes at
a calm pace. Each row is one shot: what is on screen, and what to say over it.

| Time | On screen | Say |
| --- | --- | --- |
| 0:00–0:20 | **Visual 1.** `results/figures/phase0_class2_abrupt_fracture.png`: an image with the onset line marked. | "An atomic force microscope draws its image one line at a time. If the tip breaks or wears down half-way, every line after that is wrong, and you usually notice only when the image is finished. Our goal: raise an alarm within a few lines, using only the lines scanned so far." |
| 0:20–0:50 | **Visual 2.** `results/figures/demo_scan_val_042.gif`, played once. Pause on the frame where the title turns red. | "Here is a scan arriving line by line. Our detector watches each new line with two alarms. The first is a simple statistical test: a damaged tip can only add height, so a sudden upward jump across the whole line is suspicious. At line 340 the tip fractures. One line later, the alarm fires, and the detector names the damage: abrupt fracture." |
| 0:50–1:15 | **Visual 3.** `results/figures/demo_scan_val_034.gif`, played once. | "Slow wear has no sudden jump. For that, a small neural network looks at the last 33 lines and notices the image losing sharpness. It was trained only on simulated scans. Here the tip starts blunting at line 206, and the alarm comes nine lines later. Both signals are plotted for every line, so you can always see why an alarm fired." |
| 1:15–1:40 | **Visual 4.** `results/figures/phase5_summary.png`. | "On the 50 validation scans, streamed through the organizers' own scoring code, we catch 33 of 40 damaged scans, 20 of them within one line. The median delay is two and a half lines, against 184 for the baseline, with the same single false alarm. It runs at about two milliseconds per line." |
| 1:40–2:00 | **Visual 5.** `results/figures/phase4_confusion.png` on the left, `results/figures/phase4_tip_reconstruction.png` on the right. End on the repository address. | "After the alarm we also name the damage type, with a macro-F1 of 0.78, and estimate the tip shape before and after. What is still hard: very slow blunting and faint changes on thin fibers, which we catch late. Everything is reproducible with one command. Thank you." |

## Recording notes

- Record the two GIFs from `notebooks/demo.ipynb` instead if you prefer a live screen capture:
  run the cell and the picture updates in place.
- Numbers quoted above are from `results/metrics.md` (validation, thresholds from the training
  scans). If the evaluation is re-run and a number changes, change it here too.
- Keep the limits sentence in the last shot, so the video does not promise more than the results show.
