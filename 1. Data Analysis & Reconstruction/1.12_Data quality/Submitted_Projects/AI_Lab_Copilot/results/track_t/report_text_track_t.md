# Track T for the report: tip shape from a network (2026-12-17, for the report draft)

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


Status: by track T, revised 2026-12-17 morning (PC 3) with t11 final, t12 and t13 (free shape, run on PC Nick), in the
users' framing (what works and what it gives the user; limits as a short outlook). All numbers are from simulated scans (the
organisers' simulator on our own seed lists, or the official val set where stated).

## Half page

**The tip, read from the scan itself.** A small transformer (`copilot/learned/`, CPU, 2.4 to 3.8 s per damaged scan) reads
the last 128 lines of trace and retrace and draws the tip as a height map, live during the scan; after the tip alarm it supplies
the tip radius of the organisers' reconstruction. On 240 fresh simulated damaged scans its tip-shape error is 3.44 nm, against
7.32 nm for a constant 18 nm tip and 4.27 nm for Villarrubia's blind estimate; on the 102 of them with a blunted or fractured
tip (the kinds whose radius is scored) its radius error is 7.79 nm against 10.27 and 11.99 nm. On the official validation scans:
tip shape 1.71 nm (6.95, 6.38), radius 7.83 nm (9.65, 9.96). Removing the drawn tip from the image brings it almost as close to
the true surface as removing the true tip (0.71 / 0.69 / 0.99 against 0.60 / 0.56 / 0.77 nm for blunting, fracture, debris).

**Worn and double tips, drawn as they are.** A second network draws the tip freely, without a round form. On simulated scenes
of the demo's kind with tips it has not seen, its tip lies within 1.1 to 1.5 nm of the true one from 48 lines after the alarm
on, closer than the best possible round tip (2.4 nm), and it shows to which side a lopsided tip wore in 9 of 10 cases. It also
draws a second apex: in the demo scene within 5 nm in 80 % of windows; on the earlier tip map's test (same windows, same rule)
35 % against 2 %. The demo video uses this network. For the organisers' fibres and rings a dedicated shift output places an
observable second apex within 5 nm in 4 of 5 windows at 5 nm pixels and in 40 % at 1 nm pixels, and reports one where there is
none in 1 to 4 % of windows; trained on the demo's kind it finds it in 48 of 48 demo runs.

**Outlook.** All results are simulated. Each tip network is strongest on the kind of scene it was trained on; one network for
all sample kinds is the next step. On sparse scenes Villarrubia's estimate is the better partner (track A).

### Fixed wordings for numbers that appear twice
- **102 and 240:** 240 fresh simulated damaged scans (track A's `d16_tip_table.py`, first 240 of `mix_final4`). Tip shape and
  surface: all 240. Radius RMSE: the 102 of them with class 1 or 2 (blunted, fractured), because the organisers score the radius
  only there. Track A's "102 new scans" is the radius claim. Same split on val: radius 20 scans, tip shape 34 scans. (The previous
  version of this text had the two counts the wrong way round.)
- **Radius on val:** 7.83 against 9.65 nm on 20 official scans; the gain over the constant tip is not settled there
  (-1.8 nm [-4.1, +0.4]). The claim rests on the fresh scans (-2.5 nm [-3.2, -1.8], 102 scans), as in track A's write-up.
- **Second apex, which number is which:** "4 of 5 windows at 5 nm pixels" = t7 (shift output), 81 % of the 5 nm part of 1,081
  unseen windows (43 % over both pixel sizes); "40 % at 1 nm pixels" = t11 (4 x 4 averaging view) on 559 separable 1 nm windows
  of the organisers' scenes; "1 to 4 %" = t9's false finds; "35 % against 2 %" = t13 against t10 on t10's 205 separable
  windows with t10's map rule; "80 %" = t13 on t10's 225 demo-scene windows. Not to be set against each other across sets.
- **Demo:** "48 of 48 demo runs" = t12 on track B's gate (12 seeds x 4). Track B's own gate for t13 = 10 of 10 test scans not
  worse. The classical finder's "24 of 24" is a third test and is no longer in the half page.

## Internal notes (not for the report text)
- t13 comparison (06:30 read): t13 on t10's set is fair against t10: the t3 check reproduces t10's step-0 numbers exactly and the
  score is t10's unchanged code. Against t9 the windows are the same (205) but the read-out differs (map peak vs shift head):
  t9 places 33 % (69 % at 5 nm, 0 % at 1 nm), t13 35 % (44 % at 5 nm, 25 % at 1 nm). Against t7 (1,081 windows) and t11 (559
  windows) the sets differ: no direct comparison. False second peaks differ by definition too (t13 map peaks on unchanged tips
  17 %, at 5 nm pixels 24 %; t9 presence 0.7 %; t10 12 %).
- t13 weak points: on organisers' surfaces and sparse surfaces with lopsided tips it is worse than the best round tip (3.32 vs
  3.04, 3.42 vs 2.96 nm); on t10's set it draws an unchanged tip 5.6 nm off (t3 0.14, t10 0.22); on organisers' damaged tips
  2.34 vs best round 1.43 nm. Separate pieces in its maps: cutting them never helped (`t13_pieces.txt`).
- t13 code (`copilot/learned/free_shape.py`, `scratches/t13_*.py`) was built by session `ToBeAnounced` on PC Nick from track T's
  advice; track T read and checked the numbers, did not rerun them.
- Live tip error rises after about line 330 of the demo scan (the window no longer holds lines from before the change).
- The double-tip test windows were chosen with the truth (twin); in use nobody knows which windows hold a separate copy.
- Failed runs t4 to t6 (7 to 12 % on all visible double tips, chance 10 %), t8 (presence from t7's outputs insufficient), t10
  (map route, 2 %): `t-to-supervisor.md`.
- The "one in eight" (5 of 40) and scoring facts are the supervisor's subagent's reading of the organisers' code (entry
  2026-12-16 17:45), not rerun.

## Track T files for the public repo (proposal; nothing is published until the users say so)
Code and model (needed by the official reconstruction and the viewer):
- `copilot/learned/__init__.py`, `data.py`, `tipnet.py`, `train.py`, `infer.py`, `detector.py`, `tip_map.py`, `radius.py`
- `copilot/learned/models/t3_doubletip.pt` (36 MB, weights only)
Evidence behind the numbers above:
- `results/track_t/t2_fair_eval.py`, `t2_fair_eval_t3_doubletip.json`, `t2_radius_rmse.py`, `.json`
- `results/track_t/t3_tip_removed.py`, `t3_tip_removed_figure.py`, `t3_tip_removed.json`, `.png`, `t3_block_radius.py`, `.json`
- `results/track_t/t4_demo_scene.py`, `t4_hold_check.py`, `.json`
- double tips: `scratches/t4_position_head.py`, `t5_sign_check.py`, `t5_synth_double.py`, `t6_ac_double.py`, `t7_twin_check.py`,
  `t7_separable.py`, `t7_by_scan.py`, `t8_binned.py`, `t8_presence.py`, `t9_overnight.py` with `results/track_t/t5_*.json`, `t7_*.json`,
  `t8_*.json` (and `t9_overnight.json` after the run). These scratch scripts would move to `results/track_t/` before publishing.
- `scratches/t6_cpu_time.py`, `t6_speed_table.py` (CPU time, scan-speed table)
- t11, t12, t13: `scratches/t11_*.py`, `t12_*.py`, `t13_*.py`, `copilot/learned/free_shape.py` with `results/track_t/t11_view1nm.json`,
  `t12_demo_kind.json`, `t13_free_shape.json`, `t13_on_t10.json`, `t13_gate.txt`, `t13_pieces.txt`; weights of the network the video
  uses (t13) only if the users want the demo reproducible (ask PC Nick for path and size).
Not to publish: training logs and windows in `<data>/` (regenerable), the t1/t2 night models, `t2_fair_eval_sanity*`.
