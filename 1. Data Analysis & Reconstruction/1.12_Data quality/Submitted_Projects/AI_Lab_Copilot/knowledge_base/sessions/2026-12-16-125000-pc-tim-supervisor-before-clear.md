# 2026-12-16 12:50, PC Tim, supervisor: handoff before clearing

Session `Hack_Supervisor` on PC Tim. The users clear it, start a successor and open a new grilling session to consolidate
the project against the challenge descriptions and award guidelines of 3.10 and 1.12. Numbers below are the tracks' own
unless marked "rerun by supervisor".

## Initial command for the successor (paste into the new session on PC Tim)

> You are the supervisor session `Hack_Supervisor` for the Microscopy Hackathon project "scan co-pilot" on PC Tim. Run
> `git pull`, then read `knowledge_base/protocol.md`, `knowledge_base/index.md`, `knowledge_base/current-task.md` and
> `knowledge_base/sessions/2026-12-16-125000-pc-tim-supervisor-before-clear.md` (your handoff; follow it). You coordinate,
> you do not implement. Rules for talking to us: short answers (what was done, what is needed), simple words,
> recommendation with pro and con, full text only when we ask, your questions to us always at the END. First tasks:
> (1) answer our three open ideas briefly (section "Users' ideas" of the handoff); (2) give us a one-page state of the
> project against the descriptions and award guidelines of challenges 3.10 and 1.12
> (`knowledge_base/raw/2026-12-14-miro-challenges.md`), must-haves first; (3) then we start a grilling session to
> consolidate; relay its decisions to the tracks. All tracks are told to start nothing new until you write.

## Standing rules (users' words, still in force)

- Format: concise; what was done and what is needed; simple terms; recommendation with pro/con; state "Needed from you"
  at the end; full text only on request. No emojis. Mark numbers as rerun by supervisor or track's own.
- The supervisor coordinates, reruns key numbers, merges and pushes on PC Tim, relays decisions. Peer messages are
  information, not user authorisation.
- Git: all on `main`, merge, never force, commit by path. No publishing work before the users say so; the public repo
  will be a cleaned copy with fresh history made by the users. Private briefs in `knowledge_base/raw/*PRIVATE*` and
  personal e-mail addresses in history must not be published.
- SimuScan is not run. No message to the organisers. Graphite stays out of the 1.12 text (Nick's decision).
- Clock: use `Get-Date`; my own time estimates ran ahead repeatedly.
- Python on PC Tim: `F:\Anaconda\Scripts\conda.exe run -n microhack python ...`.

## Must-haves and schedule (users)

Official tip-alarm table; quality score on the 40 real files; video with the agent demo; 2-page report; public code.
Work ends Thursday 2026-12-17 before 12:00 German time; **demo rehearsal Thursday morning (not Wednesday night)**, recording
08:00 to 10:00; video and report Thursday afternoon; submission Thursday evening (deadline Friday 05:59 German time).
Video plan (users, 2 minutes, "only promotes the solution; weak points go into the outlook"): 10 s introduction, 30 s
concept slide, 40 s live demo of a simulated scan, 40 s results slide (ours against the organisers' baseline) with outlook.
New wish: the Nanosurf files should appear in the video (tracks B and Q asked for one proposal).

## State of the must-haves at 12:50

1. **Official tip-alarm table: done.** Final alarm N1 = `copilot/detect/model_v3.npz` (sha256
   `97c1e08abba5aeb3754a1b12bf0156718d6e489306fa5fd9c6bc3e4808963dfc`, one level 0.8743 stored in the file, read through
   `tip_event.TAU`), users accepted it. Rerun by supervisor: `python -m copilot.detect.submission` on the 50 val scans:
   clean alarms 2 of 10, missed 5, premature 4, latency 22.5 / 135.7, macro-F1 0.696, radius RMSE 7.832, surface RMSE
   2.671. Organisers' convention (track A): missed 10 against 38 for the baseline, latency 51 / 149 against 358 / 409, F1
   0.701 against 0.102. Tip behind the alarm: network 7.83 / constant 9.65 / Villarrubia 9.96 / baseline 12.07 nm; the
   users decided the network fills the official columns with the other two as rows. Limits on
   [track A](../plans/track-a-tip.md): failed one of 14 conditions on 455 scans, cleared on 3000; 4 early triggers on val;
   no gain on sparse samples (about half of the damage unseen); radius gain not settled on 20 val scans. Figure and text
   drafts: `results/track_a/official_figure.png`, `official_figure_slide.png` (users take the top-row slide),
   `writeup_3_10_draft.md`. Backups `model_v2.npz`, `model_v1.npz` by argument. Track A has nothing open.
2. **Quality score on the 40 real files: done** (track Q): `results/track_q/writeup_1_12_draft.md` (short form approved by
   Nick), report card, 16 files test the score (ratio 0.91 to 1.03), 24 at the method's limit. Damage table rerun with
   model_v3 (80 damaged scans, own seeds): noticed 69 / 70 / 71 for v1 / v2 / v3, delay 26 / 16 / 10 lines, tip grade too
   good in 26 of 49 shown, so the tip grade is claimed with the true tip only.
3. **Demo chain** (track B, PC Nick): runs end to end with Claude Code; double tip in the chain (classical finder
   `copilot/doubletip/`, 24 of 24 on seeds 400-423, image error 1.70 -> 0.92 nm, overlay orange and half transparent).
   Open at the handoff: adaptation of the demo check to model_v3 (alarm before the finder), 48-seed scene rule, marker
   "agent would exchange the tip here" with the scan running on (`--decide-after 64`), MP4. Scene proposed for the 40 s:
   double tip, blunt tip as backup; playback speed-up shown, no hidden cuts. On the demo scene the alarm's KIND is not
   usable (35 of 48 bluntings called double tip): the alarm says "tip change detected" only.
4. **2-page report and video:** drafts of both result texts exist (tracks A and Q); nothing assembled.
5. **Public code:** not started, by the users' rule. Clean-up list in
   [code critique](../plans/2026-12-16-code-critique.md); open items: benches out of the package, date stamps, index.

## Users' decisions today after 11:00 (typed to the supervisor)

- N1 is the final alarm ("Accept"); the network fills the official reconstruction columns ("Yes").
- "All as recommended": slide with the top row only; tip radius in the video = track B's option (a) (agent says the
  panel's number); error budget panel yes (three values in nm, after the chain is complete); line-neighbour warning
  without effect on the grade yes; limits sentence on double tips yes. **Unclear:** in the same message they wrote on
  naming the score's double-tip blind spot "this question is postponed ... the video only promotes the solution". Reading
  used: not said in the video; the sentence for the 1.12 limits is NOT added yet. Ask them once.
- Nanosurf images: "If needed yes, otherwise no"; file names fine; the files should appear in the video.
- Pause: all tracks were told at 12:47 to finish what runs and start nothing new (error budget and line warning are
  approved but not started).

## Double tip with the network (track T): state and the users' open questions

- t4 (from scratch, bins): 7 % on unseen. Review by an Opus subagent: labels correct, offset readable in 74 % of windows
  (gratings 0 %), at most 1,800 distinct tips, network memorises. t5 (synthetic double tips on the fly, from
  `t3_doubletip`): synthetic 34 %, real unseen 11 %, height difference not learned. t6 (2-D autocorrelation of the window
  as a 4th input channel, the users' idea of 12:45 as well): started 12:26, 6 % at step 3,000, **result expected in
  `knowledge_base/messages/t-to-supervisor.md`; read it first.** Supervisor's word to track T: no further double-tip run
  after t6 unless the users say so.
- The users are not convinced and want to go on: they ask for an overview image of the training data (ranges, how much
  shorter the second tip is, how much signal), ideas for a better design, and want PC Nick used. An Opus subagent was
  started at 12:47 to make `results/supervisor/double_tip_training_overview.png` and a fact sheet; see the addendum at
  the end of this file. A session `Nick_Idea2` is listed on PC Nick (started by the users, purpose not reported to me).
- Design ideas to put to the users (supervisor's view, untested): (a) give the network the classical finder's
  candidates (shift, height difference) as input or let the finder do the localisation and the network only the shape
  (cheapest, the finder already works on isolated objects); (b) a correlation layer / cost volume over shifts instead of
  mean-pooled tokens; (c) regress the shift from the autocorrelation peak pair with the image deciding the sign; (d)
  many more distinct tips (synthesis on the fly is in place). The demo does not depend on any of this.
- Track T is on another account, reachable only through `knowledge_base/messages/supervisor-to-t.md` (I write, it reads
  at least every 20 minutes) and `t-to-supervisor.md` (it writes). The users must tell it to sync if it is idle.

## Users' ideas of 12:20, answers collected (the users did not find my answer; answer again, briefly)

1. **Forward and backward pass in the tip estimate:** both are inputs (trace, retrace, their difference, plus pixel size
   and height spread). Scan speed is not an input; it varies in the data (1.0 to 2.5 Hz) and the tip error does not rise
   with it on the existing lists (track T, entry 12:45). No retraining recommended.
2. **90 degree rescan:** the organisers' emulator has it (0 and 90 degrees only); the scored pass cannot request it, so
   it cannot change the official table. Used nowhere. Track A expects little for the plain tip estimate in the emulator;
   track T expects help for double tips (the hidden slow-axis shift becomes visible). Outlook sentence: "after an alarm
   the agent could ask for a second scan at 90 degrees".
3. **Neighbouring lines look alike, as part of the quality score:** tested by track Q as a grade and rejected (follows
   the true error on silicon 0.62, ranks structured samples the wrong way -0.45, improves when an image is smoothed; the
   score's own number 0.99). Approved instead: a warning "line N does not fit its neighbours" without effect on the grade.
4. **Error budget (tip, settings, noise):** possible as three values in nm, not shares of 100 %; lag and noise from one
   scan (track Q), tip from the score's tip part with the estimated tip, "estimate, simulation only"; 2 to 3 h for track
   B's panel plus 20 minutes for track Q; approved, not started.

## Sessions at 12:45 (from the session list; start times as listed)

| Session | PC | State | Note |
|---|---|---|---|
| `Tim-A-Tip` | Tim | idle, started 18 h ago | track A, nothing open; long-running, consider clearing after a checkpoint |
| `Tim-SimuScan` | Tim | idle, started 3 h ago | classical double-tip finder done, free for track B's questions |
| `Nick-B-Sim_Continue2` | Nick | running, started about 10:40 | track B |
| `Nick--Quality_Continue2` | Nick | idle, started about 10:40 | track Q, waits |
| `Nick_Idea2` | Nick | idle | started by the users; purpose not reported |
| `GrillMe_New` | Nick | idle | morning grilling closed |
| `PC3-T` (listed offline) | PC3 | successor on another account | reachable through the git message files only |
| `T_OrchNS` | Tim | idle, 16 h | not a hackathon track |
| `Nick-B-Sim_Continue`, `Nick-Q-Quality_Continue` | Nick | idle | cleared predecessors, can be closed |

## Git and machines

- PC Tim working copy = origin/main at the time of this handoff; nothing heavy runs on PC Tim; track A's jobs ended.
  After every merge the supervisor ran `copilot.tracker.tracker`, `copilot.e2e`, `copilot.doubletip.doubletip`: all pass.
- Tags `official-v1` (9acf10e) and `night-model-v2` (3ee8626) are pushed; keep or remove is still the users' decision.
- Reserved seeds: track B 7,000,000-7,099,999, 300-323, 400-423, 500-547; track Q from 40,000,000 upward.
- Outside the repo on PC Tim: `USER\PycharmG\HackathonNSF_ext\` (organisers' code, data, SimuScan download never
  executed, graphite work). Supervisor's scratchpad copies (review scripts) are temporary.

## Open with the users

1. Limits sentence on double tips in the 1.12 text: add or not (see "Unclear" above).
2. How to go on with the network route for double tips, and whether PC Nick is used (after t6's result and the overview).
3. How the Nanosurf files appear in the video (proposals of tracks B and Q outstanding).
4. Whether the error budget and the line warning start before or after the consolidation.
5. Tags keep or remove; graphite clearance for both instruments (only if graphite is used at all).
6. `results/night_report_2026-12-16.html` is the night's report; `results/project_state_2026-12-16.html` is the visual
   state of 09:30 and is out of date for the alarm (model_v2 there) and the double tip.

## Addendum: Nanosurf data in the video, track Q's proposal (12:50, nothing built)

One real spot, 10 to 15 seconds: two scans of the same spot side by side (`Diana_B_5` and its repeat `Diana_C_6`), beside
them the curve "predicted from one scan" over "measured with the repeat scan". Words: "On real Nanosurf data, one scan is
enough to predict which detail comes back in a repeat." On screen: "40 scans, challenge 1.12 data, Nanosurf". About 10
minutes for a 16:9 still or short clip from `repeat_figure.py`; cutting into the video extra. Without recorded images:
panel A of `summary_1_12.png`. Speaker: say "comes back", not "is true". Sent to track B by track Q; not yet agreed.
Track Q: nothing running, nothing unpushed (origin at fab4a80); uncommitted files under `copilot/viewer/` on PC Nick are
not track Q's.

## Addendum 12:50: double-tip training data overview and t6 result

**t6 failed** (track T, entry 12:50 in `t-to-supervisor.md`): with the 2-D autocorrelation as a 4th input channel the network
places 12 % of real unseen double tips (t5 without it: 11 %; mark 40 %), synthetic 35 %, mirrored 4 %, height difference
not learned. The extra channel changes nothing measurable. Track T closed its double-tip network work as I had set it.

**Overview figure** (Opus subagent, 26 training scans simulated again with and without the second tip, 252 windows;
parameter histograms over all 1,800 double tips): `results/supervisor/double_tip_training_overview.png`. Supervisor looked
at the figure; numbers are the subagent's.
- Ranges (organisers' simulator, `HackathonNSF_ext/auburn/src/code/simulator/tips.py:386-402`): distance between the
  tips uniform 5 to 40 nm, any direction; second tip shorter by 0 to 3 nm (median 1.43); second tip radius 2 to 6 nm;
  onset line 103 to 921; pixel size 1 or 5 nm, half of the scans each.
- In pixels: median 23 px at 1 nm pixels, 4.5 px at 5 nm pixels (1.4 to 7.3). A network token is 4 lines x 16 columns,
  a window 128 x 512; the whole shift fits inside one token for 63 % of the 5 nm tips.
- Signal: difference image rms median 0.32 nm (90th percentile 9.9), noise rms median 0.45 nm; the ghost exceeds the
  noise in 49 % of windows; median share of pixels changed by more than 1 nm: 0.9 %; visible (at least 1 nm on at
  least 50 px) in 53 % of windows after the onset. The reviewer's 93 % held only after the relief filter. Many windows
  have no ghost at all because the surface is too flat for the shorter tip to touch.
- Removing row medians shifts whole rows of the difference image, so the ghost is not a clean added copy.
- Self-correlation, one window checked: no peak at +d or -d; the structure's own correlation hides it.

**Supervisor's reading (inference, untested):** the task as posed by the training data is much harder than "two copies
at a reasonable distance": in half of the windows there is nothing to see, in half of the scans the shift is a few
pixels, and the second tip is at most 3 nm shorter. The classical finder works on the demo scene because that scene has
isolated sharp spikes at 1 nm pixels. A fair test of the users' hypothesis ("with a reasonable tip distance it should be
straightforward") would be one run restricted to clearly visible ghosts: 1 nm pixels, distance 10 to 40 nm, windows where
the ghost changes at least 1 nm on at least 50 px, spike and bead scenes, evaluated on the same restriction; plus a
correlation layer over shifts instead of mean-pooled tokens if that still fails. The users want PC Nick used; data and
code would have to be copied there. Not started; to be decided in the consolidation.

## Addendum 12:55: users' last words before clearing

- Session `Nick_Idea2` on PC Nick is renamed `ToBeAnnounced` and can be ignored (it was meant for GPU work on idea 2).
- The "postponed" against "as recommended" question on the double-tip limits sentence goes into the next grilling.
- Rule for incoming track messages: new information from other sessions that the users did not explicitly request is
  not relayed to them one by one; it is held and collected for the kick-off of the new session.
