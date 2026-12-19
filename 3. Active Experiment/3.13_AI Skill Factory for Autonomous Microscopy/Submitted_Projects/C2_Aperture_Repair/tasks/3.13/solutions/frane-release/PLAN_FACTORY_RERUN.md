<!-- RERUN: the title says "not started"; this file is the plan only, as written on 17 Dec -->
# Plan: let the factory make the two changed skills again (not started)

**Question.** Can the factory alone, in one logged run, produce find_particles and raster_count as good as the versions an agent changed by hand? If yes, all five skills are the factory's own.

## What would change in the factory (before the run, then frozen)
1. **Better work orders.** They state what went wrong, not how to fix it:
   - raster_count: must count within 15 % on 8 and 20 nm gold, FeOx and mixed powder; particles differ in size and shape; the image may be turned and mirrored against the stage; stage moves are inexact.
   - find_particles: must work for all six request types, including 40-120 nm compact particles; needle size is defined by volume.
2. **Harder development tests.** The old factory saw one specimen per task on four seeds, so it could not notice these faults. The new one tests raster_count on 4 specimens x 3 seeds and find_particles on 6 request types x 1 seed.
3. **Better feedback.** It shows which particles were missed or invented, by size. The organisers allow true positions during learning.
4. **Full count.** Every call, token, AI minute and simulator minute is logged, also for failed or repeated steps.

Start from nothing: no code from the changed skills goes into the prompt. The lessons in point 1 came from people and agents, and the write-up must say so.

## Rules, fixed beforehand
- Seeds: development 1001-1012, final test 1201-1228. None has been used before.
- At most 16 AI calls per skill. No one edits prompts, code or skills during the run. After a crash, only "resume".
- Final test once, frozen, interleaved with the submitted version: raster_count 20 gold + 8 other specimens, find_particles 20 powder seeds.
- A factory skill replaces the submitted one only if it passes at least as many runs **and** its score is at most 0.01 lower. Each skill is judged separately. The result is reported either way.

## Expected cost (from the first run's logs: 28 calls, 56 AI minutes, 76 simulator minutes for these two)
| step | time |
|---|---|
| agent prepares and tests the changed factory | about 0.5 h, mostly simulator checks |
| AI calls: up to 32; about 0.7-1 million tokens in, 350,000-450,000 out | 1-1.3 h |
| simulator during development (12 runs of ~25 s or 6 of ~55 s per test, plus measurements) | 2-2.5 h |
| final test, 96 runs | 1.1 h |
| **total, one simulator, unattended** | **about 5 h; more if the computer is busy** |

It uses the AI quota of whoever is signed in. The price was not looked up.

## Risks
- **The main one: it may not get there.** Last time find_particles passed only at step 14, and large cubes were never solved by the factory. My guess, not a measurement: raster_count more likely than not, find_particles about even.
- 5 hours may not fit before the deadline. Running raster_count alone takes about 2.5 h and answers the clearer question.
- Other jobs on the same simulator spoil times and sometimes results. It needs a simulator of its own, restarted before the final test.

## What would be worth reporting
- **Both pass the rule:** "All five skills made by the factory, N calls, N tokens", with the hints named. This is the strongest outcome.
- **One passes:** swap that one in and say four of five.
- **None passes, but better than the first factory version** (19/36 and 12/20 on other seeds): report as "better tests and feedback helped, an agent was still needed". The submission stays as it is.
- **No better than before:** one honest sentence with the call count.
