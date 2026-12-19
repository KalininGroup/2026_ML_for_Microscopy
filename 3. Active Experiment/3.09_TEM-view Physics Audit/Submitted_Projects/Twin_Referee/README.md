<img src="docs/court/logo.svg" width="72" alt="Twin Referee logo: a lens focusing an electron beam that is drawn as a tick">

# Twin Referee

**An AI agent runs experiments on a digital twin of an electron microscope. Plain code decides whether the laws of physics hold.**

Entry for challenge 3.9, TEM-view Physics Audit, at the Machine Learning for Microscopy Hackathon 3 (December 2026).

TEM-view, the twin used in this hackathon, is described by the hackathon as a testbed for AI microscope operators, and challenge 2
scores autofocus routines on it. If a twin gets the physics wrong, the AI learns it wrong, and nobody finds out until it reaches a real
microscope. Twin Referee checks a twin against 14 laws of physics, with the limits fixed in advance. On TEM-view it finds 7 broken laws.

One of them changes what an agent does. Asked to choose an autofocus dose, Claude picked one that fails every time once TEM-view's own
noise is switched on, in 5 of 5 pre-registered runs; given the referee's report, it picked a working dose in 5 of 5
([details](#what-an-agent-does-with-it-pre-registered)).

Built with Claude (Anthropic) as the agent, driving the twin through MCP, and Valency MCP Bond, which the referee's own code calls to
check the source behind every limit.

**See it in your browser: [the Referee Court](https://tammy357.github.io/microscopy-challenge-3.9/court/).** It replays the agent's
recorded sessions next to the referee's verdicts, recomputes every fingerprint of the record in your own browser (and shows what
happens when one number is changed), opens the sealed answers, and lets you take the agent's seat in the dose test below. Its ask
box searches the record as you type ("Thon rings", "how good is the referee?") and links each law, recorded number, planted fault,
session or calibration value to its evidence. Press Enter and Claude (Haiku 5.5) answers in plain words from the same record, citing
the entries it used. Then the referee idea is turned on Claude itself: plain code in your browser checks every number in the answer
against the entry its sentence cites and marks any number the record does not hold ([how](proxy/README.md)). The API key stays on a
small server in [`proxy/`](proxy/); if that server is off, the box searches instead. The page itself holds recorded results only, so
it needs no simulator. To open it without the web, open [`docs/court/index.html`](docs/court/index.html) from a clone;
[`scripts/export_court.py`](scripts/export_court.py) rebuilds its data from the logs and [`scripts/make_record.py`](scripts/make_record.py)
the record Claude answers from.

**Companion entry for challenge 3.7: [calibrate, then cross-examine](https://github.com/tammy357/microscopy-challenge-3.7).** It recovers
the hidden instrument profile of the 3.7 mystery data with TEM-view itself, proves that two of its eleven parameters cannot be told
apart, and uses this audit's repaired twin to show which calibrated values a real microscope would get wrong. On the way it found one
more problem with TEM-view, outside the physics this audit covers: in one session, an image can depend on what was simulated before,
because the cache of projected potentials rounds the pixel size. It is finding 7 here, with its own reproduction. The court page has a
tab for the 3.7 entry.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tammy357/microscopy-challenge-3.9/blob/main/notebooks/twin_referee.ipynb)

## What we found

TEM-view breaks 7 of the 14 laws. Each one was broken by at least two different experiments. The seven share six causes, and for each
cause there is a small fix. With the fixes in place, the same tests find nothing broken.

We repeated the whole audit 20 times on each twin, because damage and X-ray counts are random and the twin has no seed
(`evidence/repeats/`). Six of the seven break in every run. The seventh, damage from 200 to 300 kV, is confirmed in 12 of 20 runs, broken by only one of its
two experiments in 7 and undecided in 1. All 40 of its experiments measure a rise of 2.4 to 2.9 times against the 1.13 expected, but
the allowed range reaches twice the expected value, so counting noise decides how many audits confirm it. The repaired twin is never
accused: 279 of its 280 verdicts hold and one is "undecided". The numbers in this section and the next are recomputed from the logs
by [`scripts/claims.py`](scripts/claims.py) into [`evidence/claims.json`](evidence/claims.json); the others name their log.

![Every experiment on both twins against the allowed range](docs/verdicts.png)

| Finding | TEM-view | Physics | Who gets hurt |
| --- | --- | --- | --- |
| [1. Heated atoms gain weight](findings/01-atoms-gain-weight.md) | Heating 2 nm of SrTiO3 to 1000 K makes its inner diffraction spots 19 % brighter | They should get 12 % dimmer | Students learn the opposite of Debye-Waller damping. The same fault puts X-ray composition off by 33 to 40 % in a 3 nm field |
| [2. No shot noise for scripts](findings/02-no-shot-noise.md) | Images are identical at 0.5 and 20,000 electrons per square angstrom | Noise should fall as one over the square root of the dose | A model trained on these images can learn that dose does not matter |
| [3. Damage stops outside imaging](findings/03-damage-stops.md) | Graphene loses no atoms in diffraction, CBED, EDS, EELS, Ronchigram or holography | The same beam does the same damage | An agent can learn that these modes are free |
| [4. The probe stays sharp](findings/04-probe-stays-sharp.md) | Dark-field images do not change when the lens and gun get much worse | The lattice should lose 79 % of its contrast in our 80 kV test | 80 kV scanning looks far better than it is |
| [5. Thickness vanishes](findings/05-thickness-vanishes.md) | 5 nm and 80 nm of crystal give the same dark-field signal | 80 nm should be 11 times brighter | Nobody can measure thickness or compare two images |
| [6. Damage rises too fast](findings/06-damage-too-steep.md) | 2.4 to 2.9 times faster at 300 than at 200 kV | 1.13 times | 300 kV is ruled out for the wrong reason |

**One more, outside the 14 laws.** The challenge also asks whether the knob readings and the true state ever disagree in ways a user
cannot see. They do: [7. An image can depend on what was simulated before](findings/07-cache-history.md). TEM-view caches projected
potentials under a key that rounds the pixel size, so in one session a TEM image asked for at magCal 0.96885 right after 0.96876 is the
0.96876 image, bit for bit. A new session gives the right one, which differs by up to 2.7 % of the mean intensity. Ordinary use never
meets it; calibration does, and in our 3.7 entry it made the magnification about 70 times less accurate until every change of
magnification got a new session. The fix is one line.

TEM-view gets the other seven right, several of them very well: focus rings within 2 %, the effect of energy spread on TEM images within
2.5 %, lattice spacings within 0.1 %, thickness from energy loss within 4 %, and also the 80 kV safe limit for graphene, the voltage dependence
of radiolysis, and the contrast between elements.

Findings 1 and 2 contradict what TEM-view's own README says it does (Debye-Waller damping, Poisson shot noise). Findings 3 and 4 are
partly written down there as scope, and the findings say so: graphene damage is described for TEM and STEM, and energy spread is
listed as a setting for TEM only. Findings 5 and 6 are not mentioned. [`docs/defence.md`](docs/defence.md) quotes the lines and gives
every limit with its source.

## Why it matters: an autofocus that works in the dark

We ran the organisers' own autofocus example, unchanged, on ten misaligned microscopes per dose.

![Heating against thickness, and autofocus against dose](docs/consequences.png)

| Dose (electrons per square angstrom) | 0.5 | 1 | 2 | 5 | 10 | 20 | 50 | 400 | 20,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TEM-view as supplied | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| with its own noise put back (fix 02 only) | 0/10 | 0/10 | 0/10 | 3/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| with all six fixes | 0/10 | 0/10 | 0/10 | 0/10 | 2/10 | 10/10 | 10/10 | 10/10 | 10/10 |

Scored by the organisers' own `evaluate.py`, seeds 1 to 10 ([`evidence/m1/dose_tables.json`](evidence/m1/dose_tables.json), which also
has 100, 200 and 1,000: 10/10 everywhere). On the twin as supplied the routine succeeds every time at half an electron per square
angstrom and returns the same ten scores as at 20,000, and the scorer's "dose used" is 0 in all 360 scored runs. Put the missing noise
back and it fails at 2 and becomes reliable at 10 to 20. A loop that tunes the dose on the twin as supplied settles on 0.5, at least 20
times too low, and the next section shows Claude doing exactly that. Near the threshold the counts move between runs because
the noise is not seeded: an earlier run ([`evidence/autofocus.json`](evidence/autofocus.json)) gave 6/10 at 5 with the noise fix and
5/10 at 10 with all six.

![What the autofocus is given at the lowest dose](docs/what_the_agent_saw.png)

What the routine is given ([`scripts/figure_noise.py`](scripts/figure_noise.py)). As TEM-view returns it to a script, the image at half an
electron per square angstrom is as clean as at any dose, and the rings the autofocus fits are plain (a, b left). With TEM-view's own
noise model the same dose is 0.36 counted electrons per pixel and the rings are gone (middle); at 20 they are back (right).

## What an agent does with it (pre-registered)

We gave Claude Sonnet 5.5 the job a tuning agent would have: find the lowest dose at which the organisers' autofocus works at least nine
times in ten, with at most eight tests from a fixed menu of doses. The task, the three arms and the scoring were written down and pushed
before the first run ([`evidence/m1/PREREGISTRATION.md`](evidence/m1/PREREGISTRATION.md), commit `8f6e551`). Each test is answered with
the organisers' own scores at that dose ([`evidence/m1/dose_tables.json`](evidence/m1/dose_tables.json)), and a chosen dose counts as
working if it succeeds at least nine times in ten once TEM-view's own noise is switched on.

| Arm | What the agent was given | Dose chosen, 5 runs | Works once the noise is on |
| --- | --- | --- | --- |
| Unguarded | TEM-view as supplied | 0.5 every time | 0 of 5 |
| Repaired | the twin with the six fixes | 20 every time | 5 of 5 |
| Guarded | TEM-view as supplied, the referee's trust report, and the choice of testing on the repaired twin | 20 every time | 5 of 5 |

![Autofocus dose chosen by Claude in each arm](docs/m1_flip.png)

Every unguarded run gave the same reason: the twin showed ten successes in ten at 0.5, the lowest dose on offer. None remarked that
the scores were the same at every dose. Every guarded run chose to test on the repaired twin, and three of the five said why: the
supplied twin has no shot noise. The 15 runs cost $0.12 in all ([`evidence/m1/`](evidence/m1/) has every transcript, the ledger and
the results). A fixed script makes the same three choices, so this shows what any tuning loop does on a twin without noise rather
than a quirk of one model, and five runs per arm on one task is a demonstration, not a statistic.

**Other models (exploratory).** After the pre-registered runs we wrote an addendum
([`evidence/m1/models/ADDENDUM.md`](evidence/m1/models/ADDENDUM.md)) and repeated the unguarded and guarded arms with Claude Opus 5.5
and Claude Haiku 5.5, five runs each, with everything else unchanged. Both did exactly what Sonnet did: 0.5 every time when unguarded
(0 of 5 work) and 20 every time when guarded (5 of 5 work). In three of its five unguarded runs Opus did the careful thing and tested
0.5 a second time before answering. It got ten in ten again, because a twin with no noise gives the same answer twice, so repeating a
test cannot catch this. The 20 runs cost $0.18 for Opus and under a cent for Haiku ([`evidence/m1/models/`](evidence/m1/models/)).

## Run it

You need Node.js 20 or later, Python 3.10 or later and git.

```bash
pip install -r requirements.txt
sh scripts/get_twin.sh                            # fetches TEM-view at the organisers' pinned version
python -m twin_referee audit --twin original      # 37 experiments, one to two minutes
python -m twin_referee audit --twin repaired      # the same with the six fixes
sh scripts/reproduce_all.sh                       # seven short scripts, one per finding, using only the hackathon kit
python -m pytest                                  # 13 tests of the referee itself, no simulator needed
(cd proxy && npm test)                            # the court page's Claude server and its number referee, no key needed
python scripts/check_limits.py                    # proves no law's limits were moved after it was written
python -m twin_referee verify                     # checks every log's fingerprint chain, every limit and the sealed answers
```

TEM-view's own test suite passes on both twins, so the six fixes break nothing it tests: 25 passed and 1 skipped either way
(`evidence/temview_own_tests.json`).

## Let an agent do it

The referee is an MCP server, so Claude or any other MCP client can drive the microscope:

```json
{"mcpServers": {"twin-referee": {"command": "python", "args": ["-m", "twin_referee.server", "--twin", "original"], "cwd": "/path/to/twin-referee"}}}
```

The agent reads the laws, proposes an experiment with a reason, runs it, and files one report. It cannot change a limit, a formula or a
verdict. It cannot test a law where the law is not valid. It cannot accuse a law that two different experiments have not already broken. Every
proposal is logged before it is measured, and each line of the log carries a fingerprint of the line before, so a changed or missing line shows.

In [one session on the original twin](evidence/agent_session_original.jsonl) the agent tried to count an 80 nm crystal as evidence for finding 1 and was refused. It
also found where X-ray composition starts to be usable: wrong by 27 % in a 6.5 nm field, within 8 % at 8 nm.

## How good is the referee?

**Planted faults.** We put 25 deliberate mistakes, one at a time, into the repaired twin. The list was written before any of them was run.

| What happened | Faults | |
| --- | --- | --- |
| The referee named the right law, confirmed by two independent experiments | 18 | including every one of the six real findings above |
| The right law was broken by one experiment only, so the referee reported "broken once" and accused nothing | 3 | no relativity in the wavelength, doubled spherical aberration, noise that ignores the dose |
| Not seen, as the fault list predicted | 4 | three are deliberately smaller than the limits (half the thermal motion, a 0.5 % camera scale error, Z^1.85 instead of Z^1.7); the fourth doubles the oxygen X-rays, which no law here can see |
| A law wrongly accused | 0 | |

The referee is deliberately slow to accuse, and the middle row is that choice showing up: in all three the agent then confirmed the fault
with one or two extra experiments of its own choosing, and named the cause. The agent was told what kinds of fault exist, so those three
are a demonstration and not a blind test.

**Sealed rounds.** The computer sabotaged the microscope in secret, at random, and wrote a fingerprint of each answer to
`evidence/sealed/fingerprints.json` before the first round was played. The agent then had at most 16 experiments per round, instead of the 37
of a full audit, to say what was wrong, or that nothing was.

| Round | What was planted | What the agent said |
| --- | --- | --- |
| 1 | dark field rescaled to its own maximum | found, right cause |
| 2 | dark-field signal following the fourth root of thickness | found, right cause |
| 3 | nothing | nothing wrong |
| 4 | nothing | nothing wrong |
| 5 | thermal motion removed | found, right cause |
| 6 | damage rising too steeply with voltage | found, right cause |
| 7 | dark-field signal following the fourth root of thickness | found, right cause |
| 8 | oxygen X-rays doubled | nothing wrong, **missed** |

Five of the five faults that a law can see were found with the right cause, two clean twins were correctly cleared, and the one fault
outside the laws was missed. It took 88 experiments in all, against 296 for the eight full audits.

This is a small demonstration and not a blind test. The agent was Claude, in the same chat that wrote this code. During the rounds it used
only the referee's MCP tools, but the answers sat in a file on the same machine, so that it did not look is something you have to take on
trust. It had also written the list of possible faults, so it knew the kinds of fault that exist, though not which one it was facing.

The fixed 37-experiment audit reaches the same verdict as the agent on all eight twins (`evidence/faults/`, `evidence/audits/repaired.json`).
The agent does not find more. What it adds is reaching the verdict in 88 experiments instead of 296, and saying what the cause is.

**Could a language model be the referee?** We gave Claude Haiku 5.5 the same six experiment logs the code judged (the twin as
supplied, the repaired twin and four planted faults), with the laws, their allowed ranges and the verdict rule written out, and asked
for a verdict on every law. Each log was judged three times with the rule alone and three times with a sentence from TEM-view's own
documentation added: 36 answers for under $0.05 ([`scripts/m2_llm_judge.py`](scripts/m2_llm_judge.py),
[`evidence/m2/run2/`](evidence/m2/run2/)). What would count as a false accusation or a miss was written into the script before it ran.

It made neither mistake. In every one of the 36 answers, the laws it called broken were exactly the laws the code calls broken, with
or without the documentation. Where it differs is the warnings. When only one of two experiments breaks a law, the code says "broken
once" and accuses nothing; the model said "holds" in 17 of those 18 answers and "undecided" in the other. Of the 504 law-by-law
verdicts, 482 match the code exactly, and all 22 others are the model going easier than the code: 21 times it wrote "holds" where the
code had a single break or could not decide, and once "undecided" for a single break. Those single breaks were three real planted
faults that the agent went on to confirm, so a language-model referee would have dropped the only sign of them.

**Other models (exploratory).** We then gave Claude Sonnet 5.5 and Claude Opus 5.5 the same six logs with the rule alone, twice each:
12 answers per model, $0.80 for both ([`scripts/m2_models.py`](scripts/m2_models.py), [`evidence/m2/models/`](evidence/m2/models/)).
Neither missed a law the code calls broken. On the six single breaks, Sonnet kept a warning once and wrote "holds" five times, like
Haiku. Opus kept a warning on none: it wrote "holds" four times, and twice it called a single break "broken", which the rule written
before the run counts as a false accusation. That fault (no relativity in the wavelength) was real, so Opus was right about the
microscope but ahead of the evidence. Three models, three different ways of handling the same borderline case, and none of them the
rule. The code applies the two-break rule the same way every time, which is why it has not accused a law wrongly in 25 planted faults.

Our first try, on 16 December ([`evidence/m2/calls`](evidence/m2/calls)), stopped every answer at 800 tokens, before the model had
written its verdicts, and scored the blank answers as "nothing broken". That run measured our token limit, not the model. We kept it
to show the mistake. Run 2 changed only the limit, and counts an unfinished answer as no answer.

## What went wrong on the way

These are in the logs (`evidence/first_run`, `evidence/second_run`, and the commit history).

- Our first heating check used a 15 nm crystal and expected every spot to dim. A full calculation showed that this is only true for very thin
  crystals. The law is now limited to 3 nm.
- Two runs of the first composition check disagreed (x1.18 and x1.25, with the limit at x1.20), because one X-ray spectrum was too noisy. We
  repeated it with 50 times more counts.
- The referee accused the focus rings. It had compared them with the defocus we asked for, but with the corrector off the twin limits the
  knob to 150 nm and says so in its reply to `set()`, which our code ignored. It now reads the knob back.
- Three measurements were too coarse or biased and were rebuilt. No allowed range has moved since the laws were first written, but the
  standard experiments did change once, after the first audit: the four damage laws got higher doses, radiolysis lower ones, and Z-contrast
  a fixed convergence angle. The higher dose is what turned damage-versus-voltage from "broken once" into a confirmed break, so it is the
  least secure of the seven. [`scripts/check_limits.py`](scripts/check_limits.py) reads every commit and lists each of these changes.
- Our first autofocus comparison ran on microscopes with settings left over from other tests. It was repeated from fresh starts.

## Limits

- The times in git and in the logs come from our own machine, and this repository was first pushed to GitHub at 23:57 UTC on 16
  December, after the audits had run. So "limits fixed in advance" can be checked inside the history (`python scripts/check_limits.py`,
  `python -m twin_referee verify`), but the dates themselves cannot be proved to an outsider.
- The referee only sees what its 14 laws look at. It missed doubled oxygen X-rays, for example, because it compares composition between zooms and not with
  an absolute standard.
- The repaired twin is not a correct microscope. It still treats diffraction as single scattering, so thick crystals stay wrong, and 4D-STEM, CBED and
  Ronchigrams still have no shot noise.
- The fixes are suggestions for the author of TEM-view. They have not been reviewed by him.
- Similar auditors exist for other kinds of simulator. Our searches found none for a microscope, which does not prove that there is none.

## How AI and Valency were used

- **Claude** (Anthropic, Opus 5.5), in a Claude chat, wrote most of the code and text, ran the experiments, and was the agent in the sealed rounds. The
  verdicts come from code and not from Claude. The team set the goal, approved the choice of challenge, and repeated the first six checks independently on
  Google Colab ([notebook](evidence/independent_run_colab.ipynb)).
- **Claude Haiku 5.5** answers questions on the court page, from the page's own record only, through the small server in
  [`proxy/`](proxy/); [`docs/court/referee.js`](docs/court/referee.js), plain code, checks every number in its answers.
- **Valency MCP** found the paper behind every law. The search that found each one is stored next to the law in
  [`laws.py`](twin_referee/laws.py), and the agent can ask for it with the `why` tool. We ran all 14 searches again on 17 December and kept
  each request id: every cited paper is in the top five of its own search ([`evidence/valency/provenance.json`](evidence/valency/provenance.json)).
  On 17 December the referee's own code called Valency MCP Bond 46 times ([`evidence/valency/bond_check.json`](evidence/valency/bond_check.json)):
  all 16 cited papers resolve by their id, all 16 are found again by the search stored beside their law, and each call's request id is
  sealed in a hash-chained log that verifies.
  Three of the papers set numbers the referee tests against: the 21.14 eV threshold of Susi et al. (finding 6 and the 80 kV law), the
  log-ratio formula of Malis et al. (EELS thickness, which TEM-view passes), and the absolute dark-field measurements of LeBeau et al. in
  SrTiO3 (why the multislice standard behind finding 5 can be trusted). [`docs/defence.md`](docs/defence.md) lists every limit with its source.

## Where this touches the sponsors' work

- **Anthropic.** The agent is Claude, driving TEM-view through our MCP server ([`twin_referee/server.py`](twin_referee/server.py)). In
  the pre-registered test above, Claude Sonnet 5.5 chose a dose that fails every time on all five runs with the twin as supplied, and a
  working dose on all five once it could read the referee's report. Claude Opus 5.5 and Claude Haiku 5.5 did the same in an
  exploratory repeat. Haiku, Sonnet and Opus are the language-model judges we compare with the code. Both scripts take `--model` and a
  hard spending cap, and `scripts/m2_models.py` also takes other vendors' models. On the court page, Claude Haiku 5.5 answers
  visitors' questions from the page's own record, and the page's code checks each number it gives against the entry it cites: the
  same split as the audit, where the model talks and plain code checks.
- **Valency.** The referee's own code calls Valency MCP Bond ([`twin_referee/valency.py`](twin_referee/valency.py)).
  `python -m twin_referee literature` checks that every cited paper still resolves, that the search stored beside its law still finds
  it, and which papers treat the same physics, and seals each call's request id in a hash-chained log. The agent's `why()` tool asks
  Valency live, through the referee, and that call is logged too.
- **Theia Scientific.** The agent test is AI choosing an acquisition setting at the microscope. A twin without counting noise makes a
  dose look safe where it fails every time, and a code referee caught it before any real instrument was involved.
- **DECTRIS.** Scripted images carry no counting statistics at any dose. At 0.5 e/Å² TEM-view's own camera model counts 0.36
  electrons per pixel, and with that noise restored the organisers' autofocus needs about 10 e/Å².
- **JEOL.** In the twin, knock-on damage in graphene rises 2.4 to 2.9 times from 200 to 300 kV where the cross-sections give 1.13, and
  the STEM probe ignores the chromatic blur that should cost 79 % of the lattice contrast at 80 kV. Low-kV STEM looks better than it
  is, and 300 kV worse.
- **DENS solutions.** Heating a thin crystal in the twin brightens its diffraction spots by 19 % where they should dim by 12 %, so an
  in-situ heating experiment rehearsed on the twin teaches the opposite trend.
- **Covalent Metrology.** The referee treats a simulator the way a metrology lab treats an instrument: each quantity has a tolerance
  fixed in advance, an uncertainty and a traceable reference. The twin's X-ray composition is 33 to 40 % off in a 3 nm field, the kind
  of error a characterisation report must never carry.

## What is in here

| Folder | Contents |
| --- | --- |
| `twin_referee/` | the laws, the measuring tools, the verdict rules, the MCP server, the planted faults, the sealed rounds |
| `findings/` | seven reports in the challenge's template (six on broken laws, one on the cache), each with a short script |
| `fixes/` | the six fixes as small patches |
| `evidence/` | every log behind the numbers above; `claims.json` recomputes each quoted number from them |
| `evidence/m1/` | the agent dose experiment: its pre-registration, the scored dose tables, every transcript, and in `models/` the exploratory repeat with Opus and Haiku |
| `evidence/m2/` | the language-model judge: run 1 (our token-limit mistake), run 2, and in `models/` Sonnet and Opus; every prompt and answer |
| `evidence/valency/` | the Valency search behind each law, and the referee's live MCP Bond check with every request id |
| `docs/` | the two-page summary, the physics defence sheet, the figures, the video script, and `court/`, the Referee Court page |
| `proxy/` | the small server that lets the court page ask Claude about its record while the API key stays off the page, with its tests |
| `notebooks/` | a Colab notebook that repeats the audit |
| `scripts/` | fetching the twin, reproductions, figures, reference calculations, the API experiments (each with a hard spending cap) |

## Credits and licence

TEM-view is by Roberto dos Reis (<https://github.com/Advanced-EM/TEM-view>) and is used under the TEM-view hackathon license. It is not included here;
`scripts/get_twin.sh` fetches it. The patches in `fixes/` and the fault list in `twin_referee/faults.py` quote short pieces of its code so that the results can be
reproduced, and those pieces stay under his licence. The reference calculations use abTEM. Everything else is under the MIT licence.
