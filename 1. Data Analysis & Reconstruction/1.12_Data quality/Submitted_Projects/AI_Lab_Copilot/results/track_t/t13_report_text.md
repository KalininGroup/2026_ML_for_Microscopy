# t13, free tip shape: text for the report (2026-12-17)

> **Note 2026-12-17 16:00 (ToBeAnounced, t13): for the free-shape network the report quotes the HELD-OUT set**
> (`results/track_t/t13_free_shape_heldout.json`: new random streams and demo seeds 800-859, fixed in the code before scoring, scored once).
> The figures below come from the development test sets, which were looked at during training. Held-out, demo scene, new tips, at
> 48 / 128 / 308 lines after the alarm:
> - error 1.13 / 0.91 / 1.03 nm (at 11 lines per second 1.22 / 1.10 / 1.07); best possible round tip 2.44; earlier network 4.96 / 4.49 / 5.13;
>   blind reconstruction 4.39 / 2.10 at 128 / 308 lines;
> - side right 98 / 100 / 93 %; side and at least half the size 87 / 93 / 89 %; blind at 128 / 308 lines 76 / 73 % and 51 / 58 %.
> So "within 1.1 to 1.5 nm from 48 lines on" reads 0.9 to 1.2 nm held-out, and "9 of 10" reads at least 93 % held-out (the held-out tips
> were slightly easier). Spikes and pillars 1.36 (round 2.33), pyramids, a kind never trained, 1.78 (3.05); organisers' surfaces 2.87 and
> sparse surfaces 1.92, where the best round tip is better (2.46 / 1.71): outlook. A further day of training (t13b, t13c) gave a small,
> consistent gain of 0.05 to 0.1 nm, within the noise; the 06:30 network t13 stays.


**For the report (users' style):**
Our network draws the worn tip as a free height map, pixel by pixel, so a lopsided tip comes out lopsided. On simulated lopsided tips
that it never saw, it reads the shape from about 50 lines of scan after the tip changed. On the demo scene its error is 1.2 nm, against
4.5 nm for our earlier network, 4.7 nm for blind reconstruction (Villarrubia) and 2.4 nm for the best possible round tip. It names the
lopsided side in 91 % of these tips. It also gets the size right: side and at least half of the true asymmetry in 84 %, against 52 % for
blind reconstruction. The same network places a separate second apex where the scan shows one (80 % of the double tips of the demo
scene). Outlook: on flat scenes the image holds little of the tip's shape, and there the network still guesses; training on such scenes
is the next step.

**One sentence on the method change:** at step 5,000 of 132,000 the loss was changed so that the position of the apex on the tip counts
(before, a free sideways shift of the whole map was allowed); this change was decided after the test results were seen, track B's test
tips among them.

**Numbers and checks:** `results/track_t/t13_free_shape.json` (final step 131,936), `t13_gate.txt` (track B's gate, run once on the final
weights: passed, video scene 1.16 nm against 2.10 nm shown today), `t13_on_t10.json` (second apex, t10's test set and rule), `t13_pieces.txt`.
All tips and scenes are simulated: the organisers' emulator and track B's demo scene. The test tips of the main table come from the same
shape generator as the training tips, with other random draws. Faceted pyramids (a family never trained: 1.71 nm against 2.77 for the best
round tip) and track B's six hand-made tips (0.76 nm at 128 lines) come from outside it.
