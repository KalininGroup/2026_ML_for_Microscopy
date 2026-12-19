# Validation scores, 12/18 early morning

Candidates scored on the validation seeds 501–512 with `validate.py` (the factory's bench on a fast twin).
Five candidates ran at a time while about 12 factory lines were also running, so the times
(and the time part of the score) are somewhat higher than on a quiet machine.

| task | candidate | reviewed | passed | mean s | score |
|---|---|---|---|---|---|
| tem_autofocus | autofocus_A (factory, from the kit example) | pass | 12/12 | 5.2 | 0.983 |
| tem_autofocus | autofocus_submitted (`skills/`) | not reviewed | 12/12 | 3.6 | 0.988 |
| eucentric_height | eucentric_A (factory, from scratch) | pass | 12/12 | 23.5 | 0.927 |
| eucentric_height | eucentric_submitted (`skills/`) | not reviewed | 12/12 | 2.6 | 0.992 |
| center_c2_aperture | c2_A (factory, from scratch) | pass | 12/12 | 6.9 | 0.978 |
| center_c2_aperture | c2_startB (factory run 1218-003909) | pass | 12/12 | 11.3 | 0.964 |
| center_c2_aperture | c2_submitted (`skills/`) | not reviewed | **0/12** | 5.0 | 0.000 |
| raster_count | raster_A (factory, from scratch) | pass | 12/12 | 7.8 | 0.975 |
| raster_count | raster_submitted (`skills/`) | **fail** (as start of raster_count_B, 02:25) | 12/12 | 2.3 | 0.992 |
| find_particles | particles_X3 (xhigh, final) | pass | 8/12 | 33.9 | 0.599 |
| find_particles | particles_X1_now (xhigh, 04:35 copy) | pass | 8/12 | 35.9 | 0.595 |
| find_particles | particles_X12 (= X3's Loop-2 version) | pass | 6/12 | 35.0 | 0.448 |
| find_particles | particles_startB (truth-fitted factors) | fail | 4/12 | 27.8 | 0.305 |
| find_particles | particles_X15_L1 (xhigh, 6 seeds/Loop, Loop-1 version; scored 05:10) | pass | 9/12 | 24.3 | 0.694 |
| find_particles | particles_X1_final (xhigh, final; scored 05:10) | pass | 8/12 | 32.5 | 0.601 |
| find_particles | particles_X16_L1 (xhigh, 6 seeds/Loop, final) | pass (thresholds tuned on truth, disclosed: gray) | 10/12 | 28.9 | 0.760 |
| find_particles | particles_X15_L2 (xhigh, 6 seeds/Loop, Loop-2 version) | pass (detector settings tuned on truth, disclosed: gray) | 10/12 | 27.5 | 0.763 |
| find_particles | particles_X2_L4 (xhigh; reviewer: nothing fitted to truth) | pass | 4/12 | 29.5 | 0.303 |
| find_particles | particles_X10_L2 (xhigh, from scratch; 2/3 in the factory) | pass | 0/12 | 52.5 | 0.000 |
| find_particles | particles_X10_final (xhigh, from scratch, final) | pass (detection hyperparameters tuned on truth replays, disclosed: gray) | 11/12 | 64.4 | 0.755 |
| find_particles | particles_X5_final (xhigh, from scratch, final) | pass (some classifier thresholds tuned on truth labels: gray) | 10/12 | 44.9 | 0.725 |
| find_particles | particles_X17_L1 (xhigh, 12 seeds/Loop, from X15 L1; final) | pass (detection thresholds tuned on truth F1: gray) | 11/12 | 30.6 | 0.832 |
| find_particles | particles_X11_L2 (xhigh, from scratch; reviewer: no reward hack found) | pass | 5/12 | 74.4 | 0.334 |
| find_particles | particles_X2_L6 (xhigh; reviewer: "would make sense on a real instrument") | pass | 6/12 | 29.6 | 0.455 |
| find_particles | particles_X2_L7 (xhigh; final of X2) | pass (size-model choices checked on twin F1) | 5/12 | 29.5 | 0.379 |
| find_particles | particles_X19_L1 (xhigh, 12 seeds/Loop, from X15 L2) | pass (detection parameters tuned on truth F1, disclosed: gray) | 10/12 | 25.9 | 0.767 |
| find_particles | particles_X20_L1 (xhigh, 12 seeds/Loop, from X16 final) | pass (fringe thresholds chosen on truth, disclosed: gray) | 11/12 | 28.2 | 0.838 |
| find_particles | particles_X19_L2 (xhigh, 12 seeds/Loop, Loop-2 version) | pass (detection thresholds tuned on truth, disclosed: gray) | 11/12 | 22.8 | 0.852 |
| find_particles | particles_X18_L1 (xhigh, 12 seeds/Loop, from X15 L1; final) | pass (segmentation thresholds tuned on truth, disclosed: gray) | **12/12** | 27.1 | **0.917** |

Notes
- `skills/center_c2_aperture.py` fails every seed on the new kit (metric about 0.29 at the end; the pass line is 0.01).
- `skills/` has no `find_particles.py`.
- The find_particles failures of X3 are near misses (F1 0.57–0.60, pass line 0.6), on seeds 502, 505, 506 and 509,
  mostly by finding too few particles. The factory checks 3 seeds per Loop, which does not show this; lines X14–X16
  (started 04:46 from X3's final version) check 6 seeds per Loop.
- X18's version was also the start of line X22 (24 development seeds per Loop): 22/24 on its Loop-1 seeds and
  24/24 on its Loop-2 seeds, so 46/48 new development seeds plus 12/12 validation seeds.
- X17's version, as the start of line X21 (24 seeds per Loop, no agent work after the credits ran out at 07:11):
  23/24, 21/24 and 24/24, so 68/72 development seeds plus 11/12 validation seeds.
- X19's final version, as the start of line X23 (24 seeds per Loop, no agent work after 07:11):
  24, 22, 22, 21, 21 and 24 of 24, so 134/144 development seeds plus 11/12 validation seeds.
- Pass rates on new development seeds: X18 96 % (46/48), X17 94 % (68/72), X19 93 % (134/144).
- The reviewer's note on raster_submitted came from reviewing try 1 of raster_count_B, a small change of this version.
