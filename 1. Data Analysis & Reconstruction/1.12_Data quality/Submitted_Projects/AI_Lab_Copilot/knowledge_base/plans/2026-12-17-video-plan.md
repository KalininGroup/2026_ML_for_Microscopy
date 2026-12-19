# Submission video: plan

Updated: 2026-12-17T13:15:00+01:00 (session `GrillMe_New`, PC Nick). Status: **done**: version 9 is the final video, accepted by
the users on 2026-12-17 (section "FINAL" below). The sections further down are the history in the order they were
written; where they differ from the FINAL section, the FINAL section holds.
The users' own written plan (story and slide order) is the base; it replaces the earlier outline
(introduction, concept slide, live demo, results slide).

## Objective and done-check
One video of 2:00 for both challenges (3.10 and 1.12), uploaded as an unlisted YouTube video and linked from the
guided tour (`tour/index.html`) and the README. Done when: the cut is finished Thursday 2026-12-17 by 11:00, voice and
webcam recorded by 12:00, every number on screen confirmed by the track that owns it.

## Story and slide order (users' plan)
Drawn story in flat 2D, **style A** (ink outlines on white, one blue accent `#2580e0`, Segoe UI). Sketches:
`video/sketches/characters.html`, `video/sketches/corner_layouts.html`.

| Part | Seconds | Content |
| --- | --- | --- |
| Hook | 12 | **Hector** (the operator, lab coat) at the AFM; the monitor shows a cut-out of a real Nanosurf scan (Clara_B_3); three question marks: Tip, Noise, Settings |
| Agent | 6 | The agent figure (three knobs on its head) comes in. "Help me!" / "Say no more." |
| MCP | 8 | Agent, line to the MCP logo with the word "MCP", line to a text box (the first tool); the text box becomes a wrench symbol; the group shrinks to a small chain at the side |
| Quality (1.12) | 18 | One-page report of Clara_B_3: 15 nm smallest reliable detail, noise 0.07 nm, feedback lag 0.10 nm, "no sign of a blunt tip, radius at most 40 nm". Bubble: "Trust this down to 15 nm." |
| Tuning | 12 | Tuning result, and variable speed as a second line (wording below). Bubble: "Same quality, faster." |
| Scene (3.10) | 35 | Lopsided scene, scan view only (scan left, tip estimate right, quality and error budget below), then the truth comparison. One bubble at the decision: "I decide what to do." |
| Overview and final | 22 | Agent back on the main stage with MCP and five wrenches; the tools move above Hector, the question marks go, Hector is happy. Final screen: five tools, one number each, "details: HTML guide" |
| Transitions | 7 | |

Time budget accepted for now, adjustable on Thursday. Animations other than the tip view stay short.

## Decisions
- **Scene:** the lopsided scene is the only moving scene; the double-tip scene goes to the tour. Showing the tip exchange:
  only if time is left, decided later. 35.0 s = 31 s of scan view with a short hold + 4 s truth page; no tuning page, no
  report page; playback 2.2 times instrument speed, shown on screen. Candidates (track B, CPU renders of 2026-12-16):
  `h24`, `h21`, `h25`, `h29`, `h22`, `g1_lopsided`, each `video_scan35.mp4` in PC Nick's `mcp_agent_runs/<run>`; ranking
  `results/track_b/lopsided_11_runs.txt`. The users pick on Thursday morning.
- **Tip source:** both versions are made (tonight's: network up to the change, classical reconstruction after it; and,
  if the free-shape network passes track B's gate at 06:30, a re-recorded version with it, about 07:45). The users choose
  after seeing the network. The screen names the source either way. Voice line, two versions: "The tip shape you see is
  estimated by our neural network, live from the scan lines." / "... is reconstructed live from the scan lines."
- **Five wrenches:** Quality check, Tuning, Tip alarm, Tip shape, Report. They are shown as the agent's tools although the
  MCP server has seven tools with other names (`set_goal`, `tune_settings`, `wait_for_event`, `get_status`, `act`,
  `get_report_facts`, `save_report`); the voice never says "five MCP tools"; the tour carries the mapping.
- **Hector:** the operator figure carries his name "Hector" as a label below his feet (users, 2026-12-16 about 22:25,
  after the supervisor's note that Hector Corte-Leon is the Nanosurf organiser of 1.12).
- **Agent figure:** stands for any autonomous AFM agent; "our contribution is the MCP server with the tools" (users). No
  label on the figure. Claude Code is named in the voice (approved sentence, see track B's report text).
- **Little text:** bubbles minimal; no numbers beside the tools during the slides; plots with clear labels; the viewer
  must not need to pause. Badges on data slides: "REAL SCANS, Nanosurf" or "SIMULATED SCAN".
- **On content slides** the agent is only its head, with the MCP logo (no word) and one wrench per tool so far; the
  wrenches are added one by one, not bubbles. Place of this chain: **a rail at the right** (users, about 22:15; draft 1 of
  `video/sketches/corner_layouts.html`), content at 88 % size top left (1690 x 950), webcam bottom right, one free line
  below the content for the tool's name and the source of the tip picture.
- **Voice:** the users narrate, no role play; the speech bubbles carry the agent. About 245 words. Split: Nick hook, agent,
  tuning; Tim MCP, quality; scene Tim then Nick; final both.
- **Webcam:** both users in one shot from the Mac webcam during the voiceover, small inset bottom right.
- **MCP logo:** the official one. Source: Model Context Protocol project, `github.com/modelcontextprotocol/docs`
  (`favicon.svg`, MIT licence), taken from Wikimedia Commons, `File:Model_Context_Protocol_logo.svg`; trademark of its
  owner. Name this source wherever the logo is used (video credits, tour, README).
- **Tour and upload:** GitHub Pages for the tour; the video is named and linked there; unlisted YouTube video.
- **Tools and machines:** 2D animation built in code (SVG in a browser, frames by headless Chrome, ffmpeg). Long renders
  on PC Tim (session `Tim-SimuScan`), output to `F:\MicroHack_video` there, never onto G:. Scene renders on PC Nick's CPU.
  A Blender version only after the 2D video is safe (users: "the 2D design is even better").

## Wording that the tracks set (use as given)
- Quality (track Q): "Its noise estimate was checked on 33 pairs of real repeat scans." Say it with the noise value, never
  with the 15 nm (those include feedback lag, checked in simulation). Credit on the slide: "Scan from the data of
  challenge 1.12, Nanosurf". The scan is real, the cross-section is a sketch.
- Final screen, quality: "Noise estimate checked on 33 pairs of real repeat scans, gap 0.01 of 1" (median gap between the
  prediction from one scan and a real repeat; pairs share scans, not independent).
- Tuning: "same image error, 1.4 to 2.8 times faster (simulation)".
- Variable speed (track B): "Variable speed: about half the scan time at equal error on structured samples (simulation)",
  with "The recorded scene uses a constant, tuned speed." beside it; do not add this saving to the tuning's gain.
- Tip alarm: "30 of 40 tip changes found, organisers' baseline 2" (organisers' counting, simulated validation scans).
- Tip shape (track B, for `h24`): "Worn tip, shape error: 7.5 nm without estimate, 1.8 nm with it (chosen simulated scan)".
  The number must match the truth page of the video used (h21 2.0, g1 2.1, h25 2.1, h29 2.5 with delivered tip 6.7,
  h22 3.0 nm). Say "shows the lopsided side", not "the exact shape".
- Agent's judgement: "right decision in 30 of 36 runs, fixed rule 24" (strict reading). Do not say the agent always decides
  the same way in the lopsided scene: with the same goal it kept the tip in 7 of 11 recordings and exchanged it in 4.

## Times inside the 35 s scene (track B, seconds from the start)
| Run | Alarm | Hold | Decision | Lopsided shape from | Truth page |
| --- | --- | --- | --- | --- | --- |
| h24 | 10.2 | 13.1 | 16.1 to 19.6 | 22.9 | 31.0 |
| h21 | 10.6 | 16.4 | 19.4 to 22.9 | 15.7 | 31.0 |
| h25 | 10.6 | 13.5 | 16.5 to 20.0 | 21.9 | 31.0 |
| h29 | 10.2 | 13.1 | 16.1 to 19.6 | 21.8 | 31.0 |
| h22 | 10.0 | 15.8 | 18.8 to 22.3 | 15.4 | 31.0 |
| g1_lopsided | 9.9 | 12.8 | 15.8 to 19.3 | 21.9 | 31.0 |

A re-recorded network version will have other times.

## Decided in round 3 (users, 2026-12-16 about 22:30)
- Variable-speed line and its note go on the tuning slide, wording as in the section above.
- No new runs with other wear shapes; tour and report use track B's existing five-shape test.
- Closing frame: "Tim Seifert, Niclas Tim Przibylla"; credits to the organisers of 3.10 (Mohtadin Hashemi, Auburn University)
  and 1.12 (Hector Corte-Leon and Hans Gunstheimer, Nanosurf); MCP logo source; repository address; "guided tour in the
  repository". No affiliation unless the users give one.
- Final join by one script on PC Tim (animation, scene, webcam, voice). The six scene videos travel through the private
  repository under `video/scenes/` (about 24 MB).

## Open
1. ~~GitHub account and name of the public repository~~ Given by the users through the supervisor, 2026-12-17 about 07:20:
   `github.com/TimS57gtw/MiniMagic_MicHack26` (in `CONFIG.final.repo`). The tour's Pages address is not printed until the
   supervisor confirms it. The free-shape network trains on during the day: if its numbers improve, the final-screen tip
   line changes (it is the `error` pair of the run in `CONFIG.scene.runs`).
2. Final wording of the voice track per part (keypoints accepted; draft 1 below waits for the users).
3. Which of the six scenes, and classical or network version: users, Thursday morning.
5. Whether `video/` (sources, scene videos, pictures of the real scan) goes into the public repository.
6. Two tip sources named in one video (network at the decision, reconstruction after it): keep or not.
4. Fallback if a recording fails: `g1_lopsided` (classical version) is the fallback scene; animation version 1 with simple
   moves is the fallback cut.

## Users' review of 2026-12-17 about 09:40 (through the supervisor): pick and change list
**Pick: the network version `h24_net`.** Changes asked for, and who does them:
- Animation (this session): "Say no more." bubble must point at the agent; first three parts shorter (new timeline: hook
  0 to 10, agent 10 to 15.5, MCP 15.5 to 24, quality 24 to 45, tuning 45 to 58, overview 58 to 61, scene 61 to 96, final
  96 to 120); quality slide builds up in three steps (scan image, height-profile sketch, 15 nm with inset), without the
  sentence "Judged from this ... to scale", with a box "Challenge 1.12"; tuning slide says what is tuned (feedback gains
  Ki and Kp, setpoint, scan speed) and "same error, 1.4 to 2.8 times less scan time"; transitions quality to tuning, back
  to the quality slide as overview, then from the tip into the scene (built as zooms, not shape morphs); the Report wrench
  appears at the agent's decision, not in the final part; last slide: "1.12" / "3.10" beside each tool (Quality check and
  Tuning 1.12; Tip alarm, Tip shape, Report 3.10: default of the session, users may change), Hector and the agent wave in
  the last 2 s.
- Scene picture (track B): box "Challenge 3.10"; "The agent gets notified" in place of "the agent would not exchange it
  yet"; tip grey while assumed, blue once estimated (the Tip shape wrench appears then); thin grey lines between the
  sub-windows; no footer "Scan simulated ..."; a second green line "New quality determined", also in the quality plot; no
  "Pause shown for x seconds"; dim line numbers in steps of 128; "AGENT" and a box around the agent's decisions.
- Still valid: a swap of the scene after 15:00 by track B's replay (same times and decisions, new tip pictures and
  numbers), so the voice names no number that would change.

## Candidate for the cut, 2026-12-17 about 10:00
- **`F:\MicroHack_video\final_h24_net_v3.mp4` on PC Tim** (`Tim-SimuScan`): 120.00 s, 1920 x 1080, 30 fps; animation at
  commit `d570708` (users' review pass), scene `video/scenes/h24_net.mp4` at commit `6387659` (track B's nine changes).
  15 frames looked at there, all as specified; the same frames at 60.7, 61.2, 66, 69, 73, 78, 93 and 96.3 s looked at on a
  15 fps join on PC Nick. Not watched whole by a session; no sound, empty webcam box.
- Order of events in the scene: tip grey (assumed) until 6.9 s, then blue (first network estimate), Tip shape wrench;
  alarm 11.0 s, Tip alarm wrench; decision 15.2 to 18.7 s, Report wrench and bubble; truth page 31.0 s. Order of tools on
  rail and last slide: Quality check, Tuning, Tip shape, Tip alarm, Report.
- In the keywords below the scene part is replaced: 61 to 68 scene start (Tim); 68 to 72 tip turns blue: grey is the
  delivered assumption, blue is estimated live by our neural network (Tim); 72 to 76 alarm (Nick); 76 to 80 decision, "in
  this run it keeps the tip, and says why" (Nick); 80 to 92 the estimate shows the lopsided side, the tip is removed from
  the image (Nick); 92 to 96 truth page (Tim).
- Built weaker than asked: the transitions are zooms, not shape morphs; the quality slide is track Q's picture uncovered in
  three steps. Open remarks: the tuning slide still carries the note about the recorded scene's constant speed; the tip
  size on screen changes from 28 x 16 nm (73 s) to 27 x 19 nm (78 s), taken to be the estimate refining, not confirmed
  with track B; the truth page keeps track B's own small line about the true tip.

## Second review by the users, 2026-12-17 about 10:05 (through the supervisor), and its state at 10:35
- Animation (this session), all built, commit `250db4e`: one symbol per tool with a small wrench in the tile's corner
  (Quality check: noisy profile line; Tuning: stopwatch; Tip shape: tip; Tip alarm: warning triangle; Report: written
  page); quality slide: heading "Image quality score" over our own 15 nm box, placed lower, and the note "tip error
  unknown" in place of "No sign of a blunt tip / radius at most 40 nm" (users' wording; tour and report keep track Q's);
  tuning slide reworded after the supervisor's fact check (tuning is a search loop guided by the quality score, variable
  speed a rule-based planner; neither is a trained model, nothing is called "live"): "Tuning, goal: same quality in less
  scan time" / "Our tuning loop sets gains (Ki, Kp), setpoint and scan speed, guided by the quality score" / "same error,
  1.4 to 2.8 times less scan time"; "Variable speed" / "Our speed planner decides line by line where to scan slow and
  where fast" / "about half the scan time"; bubble at 100 s centred over the agent; wave from 114 s.
- Scene (track B), announced for about 10:45, event times unchanged: AGENT box also around goal and noticed, word vertical
  at the left; "Scan 1 first tip" replaced by a title such as "Application on a digital-twin scan"; line, scan time and
  playback at the bottom; truth page "Tip estimation accuracy" with the estimated tip at the end against the true one.
- Track B on the tip size changing on screen (28 x 16 to 27 x 19 nm): the estimate sharpens as more lines are scanned with
  the new tip; do not say "converges" (error about 1.1 nm from line 240 on, 0.65 at line 320, 1.1 at line 511).
- Asked of `Tim-SimuScan` at 10:30: render `F:\MicroHack_video\h24_net_v4`, join with the present scene to
  `final_h24_net_v4.mp4`, and join again with track B's next scene to `final_h24_net_v5.mp4`. A 15 fps join on PC Nick
  with the present scene was looked at (frame at 78 s: five different symbols on the rail, AGENT box, bubble).

## State at 10:45 on 2026-12-17: current candidates
- `F:\MicroHack_video\final_h24_net_v4.mp4` on PC Tim (10:33, `Tim-SimuScan`): animation `250db4e`, scene `6387659`;
  120.00 s, 1920 x 1080, 30 fps; seven frames looked at there, all as specified. Usable as the picture for the voice
  recording.
- Track B's scene with the second-review points is pushed: `video/scenes/h24_net.mp4`, commit `6625730` (10:36), same
  event times. **`F:\MicroHack_video\final_h24_net_v5.mp4` exists since about 10:45** (`Tim-SimuScan`: animation `250db4e`,
  scene `6625730`; 120.00 s, 1920 x 1080, 30 fps; frames at 66, 78 and 93 s as specified): the current picture for the cut. The same join was made on PC Nick with the 15 fps animation and looked at in frames at 66, 73, 78 and 93.5 s:
  badge "CHALLENGE 3.10", title "Application on a digital-twin scan", grey tip before the first estimate, blue box with
  "AGENT" around goal, noticed and decision, counters small at the bottom, truth page with "Tip estimation accuracy" and
  "Tip at the end" (estimated, blue, beside true, grey), all present; rail and free line match the scene at each time.
- Nobody has watched a candidate whole except the users; no sound and an empty webcam box until their recording is joined.

## Users' decisions of 2026-12-17 about 10:40 (through the supervisor)
- The note on the quality slide is "tip error unknown", final.
- GitHub Pages for the tour: yes, this afternoon; the Pages address is not printed before the supervisor confirms it.
- Machine-learning versions of tuning and variable speed are training today (final 15:00). If one passes, only the numbers
  and a short text hint on the tuning slide change; the voice stays. So the tuning slide's text lines and numbers stay
  config values (`CONFIG.tuning.a`, `CONFIG.tuning.b`, and the tuning line in `CONFIG.final.lines`); the owning track gives
  the new lines and numbers with their conditions. Track B's replay swap of the scene after 15:00 is accepted.
- Keyword correction sent at 10:50 so that the voice fits both versions: tuning part "tool two, tuning / goal: same
  quality in less scan time / our tool sets gains, setpoint and speed, guided by the quality score / the agent only calls
  it / simulation: same error, 1.4 to 2.8 times less scan time" (or no number spoken, if the numbers may change); do not
  speak "loop", "planner", "trained", "model" or "live".

## FINAL: version 9 (2026-12-17, 13:10); status of this plan: **video done, accepted by the users**
- The users watched version 8 and accepted it, including the mismatch at the decision. One last change made version 9: the
  note "The recorded scene uses a constant, tuned speed." is removed from the tuning slide (the report states it instead;
  track B's condition is dropped by the users). Nothing else in the video changes any more.
- **`final_h24_net_v9.mp4`** (PC Nick, external data folder `video_render` on F:; 12.3 MB): h264 1920 x 1080, 30 fps, 3504
  frames, 116.800 s; sound aac 48 kHz mono, identical to version 8's (difference of the tracks -91 dB), so version 8's
  sync check holds. Frames at 51.5 s (no note) and 70.7 s (alarm, webcam in the box) looked at. Sent to the users' devices.
- **`final_h24_net_v9_picture.mp4`** beside it (8.7 MB, no sound, no webcam, the empty webcam box painted white; join option
  `-HideBox`): candidate for the public repository, where the users want the animation without their recording; they choose
  between it and `final_h24_net_v7.mp4`. No video file is in the repository; the session `Publish` on PC Tim says where
  the chosen file goes.
- Sources: commit `d236145` (`note: ""` in `CONFIG.tuning`, `-HideBox` in `video/join.ps1`).
- Still open by the users' rule: a swap of the scene after 15:00 by track B's replay, only if it passes; then the timing
  of version 9 and the two holds must be kept (see version 8 below), and the `error` pair of the run if the numbers change.

## Version 8, the complete video with the users' voice and webcam (2026-12-17, 12:53): method and checks
- **`final_h24_net_v8.mp4`** on PC Nick (external data folder `video_render` on F:; 12.3 MB), sent to the users' devices;
  sources at commit `63a3181`. By ffprobe: h264 1920 x 1080, 30 fps, 3504 frames, 116.800 s; sound aac 48 kHz mono.
  Version 7 is untouched as the fallback without sound.
- Made from the users' recording `Recording_Candidate0.mov` (PC Nick, external folder `Recording` on F:; 122.0 s; not in
  the repository, and neither is the transcript). Cut: recording 3.40 s (after a spoken "3, 2, 1") to 120.20 s. Sound
  levelled with ffmpeg loudnorm only (mean -40.8 dB to -17.3 dB).
- Method (`video/README.md`): `video/transcribe.py` (faster-whisper, CPU, word times; temporary env `envs/v8` and work
  folder `v8_work` on F:, kept); part starts and moments in `CONFIG` of `video/anim/anim.js` set from the word times; the
  scene keeps its speed, `video/scenes/h24_net_v8.mp4` = track B's `h24_net.mp4` (`6625730`) with 4.0 s still before the
  scan starts and the pause before the decision held 7.7 s longer (46.7 s); `video/join.ps1 ... -SceneStart 55.5
  -SceneLength 46.7 -Webcam <recording> -Audio <recording> -RecStart 3.4 -Loudnorm`.
- Part starts in the video: hook 0, agent 7.8, MCP 10.8, quality slide 20.7 (sketch 25.6, score box 33.3), tuning 40.6,
  back to the quality slide 52.4, scene 55.5 (scan starts 59.5, alarm 70.5, pause from 73.7, the scene's decision page
  82.4 to 85.9, truth page 98.2), final stage 102.2, list from 109.3, end 116.8.
- Check on the final file (its sound transcribed again; picture time minus word time): 24 of 26 moments within 0.5 s, 20
  within 0.3 s; alarm +0.02 s; outside on purpose: truth page 1.9 s before "and our numbers"; largest others: variable
  speed bar +0.50, MCP logo +0.45. 24 frames looked at; not watched whole by a session.
- Known mismatch: the scene's own page "Continue with this tip" shows about 8 s before the voice says "the agent then
  decides"; removing it would need a cut or a speed change in the scan. The bubble "I decide what to do." and the Report
  tile follow the voice.
- Said in the voice and not in the earlier keyword rules (no re-take possible): "transformer-based model", "based on the
  live quality estimate the agent decides", "vary the speed within one line", "general MCP server".
- If the scene is swapped after 15:00 (track B's replay, same recording times): build the scene file with the same two
  holds (first frame 4.0 s; frame 441 held 7.7 s) and run the same join; no new render unless numbers on the last slide
  change (`error` pair of the run in `CONFIG.scene.runs`).

## Earlier: version 7 (users' fourth change, 2026-12-17 about 11:10) and its keyword times
- **`final_h24_net_v7.mp4`**, rendered and joined on PC Nick at 11:43 (external data folder `video_render` on D:; 8.7 MB;
  1920 x 1080, 30 fps, 3600 frames, 120.000 s by ffprobe), sent to the users' devices; sources at commit `58215db`. Eight
  frames looked at (55.5, 57.4, 58.2, 58.7, 63.5, 75, 91, 95.7 s), all as intended; not watched whole by a session.
- Change: the scene starts at 58.0 s (3 s earlier) and its truth page lasts 6 s (90 to 96 s). The 3 s come from the end of
  the tuning slide (1.5 s; it now ends at 56.5 s) and from the way back to the quality slide (1.5 s left: back and straight
  into the tip). Timeline: hook 0, agent 10, MCP 15.5, quality 24, tuning 45, overview 56.5, scene 58, final 96.
- Scene file `video/scenes/h24_net_v7.mp4` (38 s) = track B's `h24_net.mp4` (`6625730`) with a 1 s still start and the last
  picture held 2 s more. Join: `join.ps1 ... -Scene video\scenes\h24_net_v7.mp4 -SceneStart 58 -SceneLength 38`. The
  afternoon replay of track B must be treated the same way.
- Scene events in the video: still 58 to 59; first quality number 62.7; tip blue 65.9; alarm 70.0; new quality 73.2;
  decision 74.2 to 77.7; truth page 90.0.
- Keyword times (texts as in version 3 below; sent to the supervisor at 11:38): tuning 45 to 56.5; back to the scan 56.5
  to 58 (no words, or "and the tip?"); scene start with the goal sentence 58 to 63; quality number 63 to 66; tip turns
  blue 66 to 70; alarm 70 to 74; decision 74 to 78; tip view 78 to 90; truth page 90 to 96 ("checked against the truth,
  simulation only / estimated tip beside the true tip / error much smaller with the estimate"); stage 96 to 108; last
  slide 108 to 120. Parts before 45 s unchanged.

## Third review by the users, 2026-12-17 about 10:55, and voice keywords version 3 (FINAL TIMES)
Built and pushed at 10:50 (origin `9ff7b14`); `Tim-SimuScan` asked for `F:\MicroHack_video\final_h24_net_v6.mp4`.
**`final_h24_net_v6.mp4` exists since 10:57, rendered on PC Nick** (external data folder `video_render` on D:; 9 MB; 1920 x
1080, 30 fps, 3600 frames, 120.000 s by ffprobe), because the render on PC Tim was stopped at about 10:50 (low memory
there; `Tim-SimuScan` waits for the users before restarting). Eight frames of the 30 fps file looked at (61.6, 66.5, 69.5,
73.5, 76.7, 79, 94, 96.3 s), all as specified. Sent to the user's devices. Track B confirmed for run `n24`: the new
sentences are true (the agent called tune_settings with 25 trial scans on a test patch, then set_speed and set_gains); the
quality score is computed by our software every 16 lines and the agent reads it through get_status, so nothing may say
that the agent calls the quality check during the scan; first quality number at 3.67 s of track B's file. Track B delivers
the afternoon replay as now (35.0 s, same times); this session applies the same 1 s hold.
- The scene stands still for its first second; the second comes from the truth page (3 s now). Done by this session:
  `video/scenes/h24_net_hold.mp4` = track B's `h24_net.mp4` (`6625730`) with the first picture held for 1 s, cut at 35.0 s.
  Scene events are 1 s later: first quality number 4.7 s, tip blue 7.9, alarm 12.0, new quality 15.2, decision 16.2 to
  19.7, truth page 32.0 (seconds from the scene's start at 61.0). The afternoon replay must get the same hold.
- Decision line: "The agent decides if the goal demands a tip change".
- At the scene's start the Tuning tile is lit ("Settings for this scan: chosen with the tuning tool"; the run's session
  holds `tuning.json` and the agent's set_speed and set_gains); the Quality check tile is lit at the first quality number
  and again at "New quality determined".

| Seconds | Part | Who | Keywords |
| --- | --- | --- | --- |
| 0 to 10 | Hook | Nick | AFM image looks off / tip? noise? settings? / the image alone does not tell |
| 10 to 15.5 | Agent | Nick | Hector asks an AI agent / we give it the tools |
| 15.5 to 24 | MCP | Tim | our part: one MCP server / five tools for the microscope / any agent that speaks MCP |
| 24 to 45 | Quality, 1.12 | Tim | tool one, quality check / one real Nanosurf scan, no reference / [28 s] separates noise from feedback lag / [33 s] image quality score: smallest detail you can trust, 15 nm / noise estimate checked on 33 pairs of real repeat scans |
| 45 to 58 | Tuning | Nick | tool two, tuning / goal: same quality in less scan time / our tool sets gains, setpoint and speed, built on our quality score / the agent only calls it / clearly less scan time, numbers on the slide (simulation) |
| 58 to 61 | Back to the scan | Nick | one question left: the tip |
| 61 to 66 | Scene start, 3.10 | Tim | now scan with the goal "count the features only, sizes and exact shapes not needed" / simulated microscope / Claude Code runs it through our MCP server / settings come from the tuning tool |
| 66 to 69 | Quality number | Tim | quality is estimated while the scan runs |
| 69 to 73 | Tip turns blue | Tim | grey: the tip as delivered, an assumption / blue: estimated by our neural network |
| 73 to 77 | Alarm | Nick | tip changes / alarm within a few lines / the agent gets notified |
| 77 to 81 | Decision | Nick | new quality determined / the agent decides if the goal demands a tip change / counting: features still separate, so in this run it keeps the tip |
| 81 to 93 | Tip view | Nick | the estimate shows the lopsided side / the tip is removed from the image |
| 93 to 96 | Truth page | Tim | checked against the truth, simulation only / error much smaller with the estimate |
| 96 to 108 | Stage | Tim | five tools, one server / measuring and alarms are our software, every tool also runs without the agent / Nanosurf adapter: complete, untested on hardware |
| 108 to 120 | Last slide | both | tip alarm 30 of 40, baseline 2 / agent right in at least 30 of 36 test runs, fixed threshold 24 / code and guided tour: address on screen |

Rules for the take: no number of the tip estimate and no tuning number spoken (both may change after 15:00); do not speak
loop, planner, trained, model, live, converges, always. Version 2 below is superseded.

## Voice keywords, version 2 (sent to the supervisor for the users, 09:55; replaces draft 1 below for `h24_net`)
| Seconds | Part | Who | Keywords |
| --- | --- | --- | --- |
| 0 to 10 | Hook | Nick | AFM image looks off / tip? noise? settings? / the image alone does not tell |
| 10 to 15.5 | Agent | Nick | Hector asks an AI agent / we give it the tools |
| 15.5 to 24 | MCP | Tim | our part: one MCP server / five tools for the microscope / any agent that speaks MCP |
| 24 to 45 | Quality, 1.12 | Tim | tool one, quality check / one real Nanosurf scan, no reference / separates noise from feedback lag / smallest detail you can trust: 15 nm / noise estimate checked on 33 pairs of real repeat scans |
| 45 to 58 | Tuning | Nick | tool two, tuning / quality is a number, so the agent tunes gains, setpoint and speed against it / simulation: same error, 1.4 to 2.8 times less scan time |
| 58 to 61 | Back to the scan | Nick | one question left: the tip |
| 61 to 72 | Scene start, 3.10 | Tim | live scan, simulated microscope / Claude Code runs it through our MCP server / tunes, watches, decides, reports |
| 72 to 76 | Alarm | Nick | tip changes / alarm within a few lines / the agent gets notified |
| 76 to 80 | Decision | Nick | goal was only to count / features still separate / in this run it keeps the tip |
| 80 to 92 | Tip view | Nick | tip shape estimated live by our neural network / shows the lopsided side / tip removed from the image |
| 92 to 96 | Truth page | Tim | checked against the truth, simulation only / error much smaller with the estimate / measuring and alarms are our software / Nanosurf adapter: complete, untested on hardware |
| 96 to 108 | Stage | Tim | five tools, one server / every tool also runs without the agent |
| 108 to 120 | Last slide | both | tip alarm 30 of 40, baseline 2 / agent right in at least 30 of 36 test runs, fixed threshold 24 / code and guided tour: address on screen |

Notes: no number of the tip estimate is spoken; "asks for evidence" of the approved sentence is left out because the agent
did not ask for the rescan in `h24_net`; "in this run it keeps the tip" (9 of 17 recordings); the agent does not see the
network's tip picture; variable speed is on the slide, not spoken.

## Voice track, draft 1 (written by the session in the night, NOT yet read by the users)
About 250 words, about 100 s of speech in 120 s. Times are those of animation version 1.

| Part | From, s | Who | Text | Words |
| --- | --- | --- | --- | --- |
| Hook | 0 | Nick | "An AFM image looks off. Is it the tip? The noise? The settings? From the picture alone, nobody can tell." | 21 |
| Agent | 13 | Nick | "So Hector asks an AI agent. And we give that agent the right tools." | 14 |
| MCP | 20 | Tim | "Our part is an MCP server. Through it, any agent that speaks MCP gets five tools for the microscope." | 19 |
| Quality | 29 | Tim | "Tool one, the quality check. From one real Nanosurf scan, without a reference, it separates noise from feedback lag and gives the smallest detail you can trust. The noise estimate was checked on 33 pairs of real repeat scans." | 39 |
| Tuning | 48 | Nick | "Tool two: tuning. Quality is now a number, so the agent can tune speed and gains against it. In simulation: the same image error, 1.4 to 2.8 times faster." | 29 |
| Scene, start | 61 | Tim | "Now a live scan, simulated. Claude Code runs it through our MCP server: it tunes, asks for evidence, decides and writes the report." | 22 |
| Scene, alarm (about 71) | 71 | Nick | "The tip alarm fires. The agent has early lines scanned again. The goal was only to count, so it keeps the tip." | 22 |
| Scene, tip view (about 84) | 84 | Nick | "The tip view, reconstructed live from the scan lines, shows the lopsided side." (network version: "... estimated live by our neural network, shows ...") | 13 |
| Scene, truth page | 92 | Tim | "The measuring and the alarms are our software. An adapter for Nanosurf instruments is in the same server, complete but untested on hardware." | 23 |
| Final | 100 | both | Tim: "Five tools, one server. Our tip alarm finds 30 of 40 tip changes, the organisers' baseline 2." Nick: "With another goal the agent decides differently: right in at least 30 of 36 test runs, a fixed threshold in 24. Every tool also runs without the agent. Code and a guided tour are in the repository." | 53 |

Notes for the users: (1) the approved who-does-what sentence is split in two (scene start and truth page) so that the words
fit the pictures; its content is unchanged. (2) "it keeps the tip" is true for the chosen scene only; in 4 of 11 recordings
the agent exchanged it. (3) The variable-speed result is on the tuning slide but not spoken; speaking it costs about 5 s.

## State of the build (2026-12-16 about 22:40)
- Animation version 1 exists: `video/anim/index.html` + `video/anim/anim.js` (whole 2:00, drawn anew for every time; all
  words and times in `CONFIG` at the top of `anim.js`), `video/render.mjs` (frames by headless Chrome, then ffmpeg),
  `video/join.ps1` (scene, webcam and voice laid over the animation), `video/README.md`. Commit `3a9bb0e`.
- Checked on PC Nick: single frames over the whole length looked at; `render.mjs` end to end at 6 frames per second
  ("done: 720 frames, 120.00 s"); `join.ps1` with the real `h24` scene on ffmpeg 7.1. Not yet run on PC Tim
  (ffmpeg 4.0.2 there); the job was sent to the supervisor for `Tim-SimuScan`, output `F:\MicroHack_video` on PC Tim.
- Scene videos in the repo: `video/scenes/h24.mp4`, `video/scenes/h21.mp4`; the other four follow when track B has rendered them.
- Known weak points of version 1: the quality slide shows track Q's page as it is (not redrawn); the tuning slide carries
  much text; wording written by the session and not confirmed by the users: free lines "Live scan, simulated microscope",
  "Compared with the truth, which the agent never sees", "Two separate results, each against a constant speed", and a
  second quality bubble "Let's do better."; tip-shape numbers other than h24's are not in track B's wording; the
  repository address is a placeholder.
- PC Tim, 2026-12-16 about 22:45 (supervisor's report, session `Tim-SimuScan`): version 1 rendered and joined correctly on
  ffmpeg 4.0.2 ("done: 3600 frames, 120.00 s", 4 min 51 s; `F:\MicroHack_video\final_h24.mp4`, 120.00 s). Found there: a
  white flash of about 0.2 s after the scene, and unescaped address values in `anim.js` (security review).
- Polish pass, commit `dfd9fc0`: real moves between stage and rail; scene overlay fades in (0.3 s) and out (0.5 s), no
  white flash (checked on joined frames on PC Nick, ffmpeg 7.1); address values escaped or checked against the config keys.
  Scene `h21` added.
- PC Tim, about 22:55 (supervisor's report): this version rendered and joined correctly, the alpha fades work on ffmpeg
  4.0.2 ("done: 3600 frames, 120.00 s"; `F:\\MicroHack_video\\final_h24.mp4`, 120.00 s, 1920 x 1080, 30 fps; frames at 61.1,
  95.8, 96.2, 78 and 97 s as expected; overview `F:\\MicroHack_video\\v2_check.png`). Single frames were looked at, not the
  whole video. Version 1 is kept there as `final_h24_v1.mp4`.

## Scene videos: final, 2026-12-17 00:50 (track B)
- All six are final and in the repository: `video/scenes/h24.mp4`, `h21.mp4`, `h25.mp4`, `h29.mp4`, `h22.mp4`,
  `g1_lopsided.mp4` (commit `6853a2c`; each 1920 x 1080, 1050 frames, 35.000 s; checked with ffprobe). Four were rendered
  again because the strips "same lines scanned again" had been missing during the hold; in the new `h24` they are visible
  (frame looked at). Event times are unchanged.
- **Six complete candidate videos exist on PC Tim** (supervisor's report, `Tim-SimuScan`, finished 01:19):
  `F:\MicroHack_video\final_<run>.mp4`, each 120.00 s, 1920 x 1080, 30 fps, 3600 frames; the decision frame shows "Continue
  with this tip" with the bubble "I decide what to do." in all six. Two frames per video were looked at, not whole videos.
  Comparison pictures `c_h24.png`, `c_1.png`, `c_2.png` in the same folder. Remarks: `h24` cleanest "Tip removed" picture,
  quality 0.39, goal met; `h25` and `h29` joined double spots in "Tip removed" at 86 s; `g1_lopsided` clear decision,
  quality 0.40, some artefacts; `h21` quality "No number" at the decision and still at 87 s; `h22` decision late (line 334),
  widest tip estimate. In `h21` and `h22` the Tip shape wrench appears before the decision (rail shows four tools there).
  `Tim-SimuScan` recommends `h24`, second `g1_lopsided`.
- Two tip sources in one video: at the decision the scene's own page says the tip is from the network (in `h24`, `h25`,
  `h29`, `g1_lopsided`); from the lopsided shape on, the free line says "reconstructed from the scan lines". Both are true
  for their moment. Question for the users (recommendation of the session: keep, it is what happens; the voice speaks of
  the tip view only once, after the change of source).
- Track B's view for the users: `h24` first (tip error 1.8 nm, quality number on screen nearly throughout; image error on
  the truth page 2.9 nm recorded, 1.6 nm with the tip removed), `h25` second (2.1 nm, lopsided shape clearest, 3.0 to
  1.7 nm), `h21` weaker on screen (quality panel says "No number" after the alarm until close to the end).
- **Network version: the free-shape network passed track B's gate** (track B, 2026-12-17 morning): on the video scene
  1.16 nm tip error against 2.10 nm for the classical reconstruction (delivered tip 7.65), shoulder 1 degree off, better on
  10 of 10 test tips. Track B records six network versions (seeds 24, 25, 21, 29, 22, 6; run folders `n<seed>`, files
  `video_net35.mp4`, same 35 s split), videos between about 07:30 and 07:50. They are new runs of the agent: decision,
  timing and words may differ. The screen names the source ("Tip now: from the network", footer "free shape by our neural
  network (GPU)"). Final-screen line for a network version: "Worn tip, shape error: 7.5 nm without estimate, 1.2 nm with it
  (chosen simulated scan)", number to be set to the chosen video's. To do when track B reports: copy to
  `video/scenes/<run>_net.mp4`, put the times into `CONFIG.scene.runs`, render and join on PC Tim with `tip=network`.
- **Network run `h24_net`** (track B's `n24`, 06:35): alarm 11.0, hold 14.2, decision 15.2 to 18.7, truth page 31.0 s;
  playback 2.0 times. The lopsided shape is on screen right after the alarm. **The agent did not ask for the rescan in this
  run** (no evidence strips during the hold); it kept the tip: "Tip is blunter (24 nm) but has no second apex, so no ghost
  features; blobs are widened but still separate, and quality 0.39 stays above 0.3." Final-screen line: "Worn tip, shape
  error: 7.5 nm without estimate, 0.9 nm with it (chosen simulated scan)". In the config since commit `42d104e`; the scene
  file is pushed by track B as `video/scenes/h24_net.mp4`; render and join asked of `Tim-SimuScan` at 06:40
  (`F:\MicroHack_video\final_h24_net.mp4`). Voice: the line "the agent has early lines scanned again" is not true for this
  run and must go if it is chosen.
- **Network runs, result (track B, 06:55):** of six recordings only two qualify, `h24_net` and `h21_net`; in the other four
  the agent exchanged the tip. `video/scenes/h25_net.mp4` was pushed automatically and does NOT qualify: do not use it.
  `h21_net` (track B's `n21`): tip error 0.8 nm (7.6 without estimate); alarm 11.4, hold 17.8, decision 18.8 to 22.3, truth
  31.0 s; no rescan; words at the decision: "Tip is blunter (about 18 nm vs 2 nm) with no second apex, so features are
  wider but still separate and countable." Final-screen line: "Worn tip, shape error: 7.6 nm without estimate, 0.8 nm with
  it (chosen simulated scan)". Track B recommends `h21_net` or `h24_net`. In neither network run did the agent ask for the
  rescan.
- For the voice text (track B): the agent does not see the network's tip picture (its status picture and numbers do not
  contain it), so do not say it decides from that picture. With this goal and wear the agent kept the tip in 9 of 17
  recordings (7 of 11 classical, 2 of 6 network).
- Preview of `h24_net` joined on PC Nick (15 frames per second, frames at 74, 78 and 93 s looked at): the lopsided shape is
  clearly visible at the decision; the truth page shows 0.9 nm against 7.5 nm.
- **Both network candidates exist as complete videos on PC Tim** (`Tim-SimuScan`, about 07:10): `F:\MicroHack_video\
  final_h24_net.mp4` and `final_h21_net.mp4`, each 120.00 s, 1920 x 1080, 30 fps; frames at the decision and at 112 s as
  expected (two or three frames per video looked at, not whole videos). Difference: at the decision `h24_net` shows quality
  0.39 "goal met", `h21_net` shows "No number: tip changed, its damage is not yet measured" and tip "not known". The session
  and `Tim-SimuScan` recommend **`h24_net`** as the first choice; fallback classical `final_h24.mp4`.
- **Current candidates with the repository address on the closing frame** (PC Tim, `Tim-SimuScan`, about 07:35):
  `F:\MicroHack_video\final_h24_net_v2.mp4` (network scene, final screen "0.9 nm with it") and `final_h24_v3.mp4`
  (classical scene with rescan strips, "1.8 nm with it"); each 120.00 s, 1920 x 1080; only the frame at 112 s was checked
  in each. Earlier files are kept beside them.
- Tip alarm number: 30 of 40 (level set the organisers' way, no false alarm on the 10 undamaged scans, baseline 2) is the
  right number beside the baseline; 31 of 40 belongs to our own single level (2 alarms on the 10 undamaged scans). Both
  are in the README and tour; the video keeps 30.
- Public copy: `video/scenes/` and the pictures of the real scan under `video/` are not cleared for publishing; question for
  the users: is `video/` part of the public repository at all (sent to the supervisor).

## Schedule (Thursday 2026-12-17)
06:30 result of the free-shape network; about 07:45 network version of the scene if it passed; 08:00 final recordings;
11:00 cut finished; until 12:00 voice and webcam (one user leaves at 12:00); afternoon report and public repository;
evening submission (deadline Friday 05:59 German time).

## Evidence
`results/track_q/report_page_example.png`, `results/track_q/repeat_still.png`, `results/track_a/official_figure_slide.png`,
`results/track_b/judgement_36_runs.txt`, `results/track_b/lopsided_11_runs.txt`, `results/track_q/tune_report.txt`,
[track B's report text](track-b-report-text.md). Messages of tracks B and Q and of the supervisor to this session,
2026-12-16 evening, are the source of the wording section.
