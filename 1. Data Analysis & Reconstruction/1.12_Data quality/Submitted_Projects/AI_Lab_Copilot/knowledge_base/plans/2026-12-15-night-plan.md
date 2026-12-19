# Night plan: Tuesday 2026-12-15 to Wednesday 2026-12-16, 08:00

Status: Active. Outcome of the grilling session `GrillMe_New` on PC Nick with the users, 2026-12-15 about
22:15 to 23:15, on a briefing by `Hack_Supervisor`. Executed by `Hack_Supervisor` without asking the users.
Updated: 2026-12-15. Parent: [milestone plan](2026-12-15-milestone-plan.md). Track pages:
[A](track-a-tip.md), [B](track-b-sim-control.md), [Q](track-q-quality.md), [T](track-t-transformer.md).

Numbers quoted here are the tracks' own, relayed by the supervisor; none was rerun by the grilling session.

## Objective and acceptance
At 08:00 on Wednesday the users find: the night's jobs finished or their failure explained, the knowledge base
up to date, a morning briefing page, and one night report as a single HTML file. The stored official alarm
(`copilot/detect/model_v1.npz`, git tag `official-v1`) is unchanged.

## Facts the plan rests on
- Submission: Thu 2026-12-17 23:59 EST = Fri 2026-12-18 05:59 German time; about 2 minutes of video, a 1 to 2
  page summary (Google Docs preferred), a code link. No time or format stated for a live presentation
  (hackathon site, agenda page, read 2026-12-15). Own code freeze stays Thu 12:00.
- One shared Claude subscription for all sessions on PC Tim and PC Nick; limits reset at 23:30, 04:30, 09:30.
  PC 3 has its own subscription and is reachable only by the users.
- Sleep is switched off on the PCs (users, 2026-12-15). The supervisor's timed checks live only in its session
  on PC Tim, which stays open.

## Decisions of the users (2026-12-15)
1. Must exist at the end: official tip-alarm table, quality score on the 40 real files, video with the agent
   demo, summary, public code.
2. Aims: challenge 3.10 through the tip alarm, challenge 1.12 through the real-file quality score. The agent
   award is a bonus: the demo is recorded as it is, no new agent work.
3. Track T: nothing running is cancelled. A third training run with more double tips starts when the first
   ends; the users sent that request to track T themselves.
4. PC Tim: first retraining of the alarm on mixed scans, then a second retraining with extra inputs (jump from
   line to line, scene type, double-image check). The verdict of the first is written down before the second
   starts.
5. PC Nick, in this order: the 1000-scan false-alarm run (ends about 23:30); track Q's simulated repeat scans
   (1 to 2 h); idle until track A has a winner; then track B's false-alarm repeat with the new alarm (2 h). It
   does not wait for the second retraining and is redone by day if the second wins. No invented work for the gap.
6. Viewer, second version: an autonomous task for one session during the night.
7. Line wander is noted in the quality report card and does not change the grade.
8. `copilot/quality/line_level.py` may be committed to the private repo.
   Update 2026-12-17: The clearance was decided later. It is now fully cleared (publishing round, answer 15).
9. Usage: sessions that hit the limit are told to continue after each reset. If usage runs low, the order is
   tip alarm, then quality score, then simulator and demo.
10. The knowledge base is kept up to date during the night, not only at the end. PC 3 syncs every 2 hours;
    the supervisor follows track T through git.
11. No write-up or video preparation tonight. No download of the outside program SimuScan tonight.
12. The users are back at 08:00; a new briefing and a further grilling session follow.
13. Carrying the winning model from PC Tim to PC Nick during the night: a temporary side branch is allowed for
    this one purpose (user, 2026-12-15 about 23:30), as an exception to "no feature branches". The supervisor may
    use a pushed tag (`night-model-v2`) instead. Deleting the branch waits for the users' word on Wednesday.

## Rule for adopting a retrained alarm (supervisor decides alone; the users may revisit on Wednesday)
A new alarm becomes "our best" when, on fresh scans not used for training, it misses no more damaged scans
than the stored one beyond chance, its false alarms on our own simulator are clearly lower (now about 29 in
100, target under 10), and its delay is not worse. The case under the organisers' rules keeps the stored alarm
unless the new one also wins on fresh scans. The organisers' 40 + 10 validation scans serve as a final check,
never for choosing. If the outcome is unclear, the stored alarm stays.

## Mandate of the supervisor
May: set priorities, start and stop jobs of tracks A, B and Q, sync, accept or reject proposals of the tracks.
May not: force-push, delete data, publish to the public repo, contact the organisers, touch track T's runs,
overwrite the stored official alarm, download or run outside programs, reopen the decisions above.
Long jobs run as detached scripts that survive a dead session.

## Timeline
| Time | What |
|---|---|
| 23:30 | Limit reset. 1000-scan run on PC Nick ends. |
| 23:37 | Check: "continue" to each track; track A's night chain started? Track Q's repeat scans start on PC Nick. |
| 01:47 | Check: progress, knowledge base, track T through git. |
| about 02:30 to 03:00 | Track A: winner of the first retraining or "keep the stored one", written to its page. Sync; track B's false-alarm repeat starts on PC Nick. Second retraining starts on PC Tim. |
| 02:40 | PC 3: first training ends, third starts by itself (set up by the users). |
| 04:30 | Limit reset. |
| 04:37 | Check: "continue" to each track; winner passed to track B if not done. |
| about 05:00 | False-alarm repeat on PC Nick ends. |
| 05:40 | PC 3: second training ends. |
| 06:17 | Check: morning briefing into the knowledge base, sync. |
| by 08:00 | Night report (HTML) final. One more check before 08:00 for it. |

## Deliverables at 08:00
- Morning briefing page in the knowledge base: what ran, results with ranges, what failed, decisions the
  supervisor took, decisions waiting for the users (those first).
- Night report: one self-contained HTML file (figures embedded), written once the night's jobs are through,
  with plain explanations, figures and metrics. Every number marked as rerun by the supervisor or as the
  track's own. Unfinished jobs are named as unfinished.

## Proposal, not decided by the users
Forward and backward pass of a line: measured as close to a coin flip in the organisers' simulator, where the
tip changes between lines. The users' point stands for a real instrument: a tip that breaks in the middle of
a line makes the two passes differ on that line. The input stays in the alarm. Optional, lowest priority, only
if track B's session has budget left and the simulator can change the tip in mid-line without new work: a few
hundred scans from our own simulator with a mid-line break, and whether the disagreement of the two passes
marks the break line. Otherwise it waits for Wednesday.

## Waiting for the users on Wednesday morning
- SimuScan (the program behind the organisers' difficult scenes): test it or not. The users are unsure it helps.
- Forward and backward pass: is the mid-line check worth an hour.
- Real-file quality score: what leads in the write-up, the repeat-scan check or the order of the groups; what
  makes the group order hold.
- Graphite images from the Naio STM: the users hand track Q the existing data; a small extra, not a must-have.
- The adoption rule and the night's winner; publishing, including `line_level.py`.

## Priorities for Wednesday (agreed)
1. Tip alarm: take the night's winner, fix both result cases.
2. Quality score: report card over the 40 real files.
3. Numbers with ranges and figures for the write-up.
4. Demo recording with the new viewer (evening).
5. Network as tip-shape estimate only if it beats the fixed blunt tip by 18:00; otherwise an outlook paragraph.
6. Extras. Cut first when behind: further sample types, then the network as an input to the alarm, then the
   graphite extra, then follow-ups of the second retraining. The five must-haves are never cut.
