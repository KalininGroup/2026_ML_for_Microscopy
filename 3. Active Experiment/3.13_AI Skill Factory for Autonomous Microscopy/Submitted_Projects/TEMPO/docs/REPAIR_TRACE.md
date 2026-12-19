# Genuine model-driven repair evidence

Four traces, each labelled by evidence kind. Machine-readable versions: `results/repair_trace_height_pilot.json`,
`results/replay_report.json`, `experiments/compat_20261217/`. Re-run the walkthrough with `python3 -m factory demo`.

## 1. Height failure repaired by a bounded Claude proposal (historical pilot)

Evidence: `experiments/pilot/dashboard_evidence.json` (`height_repair_pilot`). A separate development experiment.
It did **not** generate the V4 or V5 controllers.

| Step | Record |
|---|---|
| Initial algorithm | Team height controller: first image pair at ±4 mrad, zero defocus; raises when no reliable parallax peak is found. **Source file not archived (unavailable); no hash.** |
| Observed failure | Seeds 4–6 after autofocus: s4 ok (+0.0291 µm), s5 ok (−0.0387 µm), **s6 `ValueError('No reliable initial parallax')`**. No Z move was made, so the residual equals the start error: **0.54254 µm** (limit 0.5). Baseline 2/3, score 0.6530. |
| Numerical feedback sent | `[{start 35.72→end 0.02913, pass, 4 frames}, {13.87→−0.03875, pass, 4}, {0.54254→0.54254, invalid, fail, 2}]`, prior retries `[]` |
| Exact prompt | “Design one recovery measurement for a simulated TEM eucentric height controller. First image pair at +/-4 mrad tilt, zero defocus, correlation unreliable on weak structure close to focus. Before any Z move, retry once with a different contrast setting. Preserve existing confidence and travel guards. Goal absolute error below 0.5 um. Return ONLY JSON array [tilt_mrad,defocus_um] of two integers. Allowed tilt magnitudes 4,5,6,8. Allowed defocus -8,-6,-4,4,6,8. Prefer strong phase contrast, moderate tilt. Avoid repeating failed settings. Numeric observations […] Prior retries []” (verbatim in the JSON) |
| Model response | `[5,-6]` |
| Model identity | `claude-sonnet-5` (Anthropic Messages API) |
| Token usage | 369 input + 8 output = 377 (measured) |
| Estimated cost | $0.000818 (estimate at $2/$10 per Mtok; no billed amount) |
| Validation of the action | Re-executed now: integers, tilt 5 ∈ {4,5,6,8}, defocus −6 ∈ {−8,−6,−4,4,6,8} → **valid** |
| Updated algorithm | Same controller plus one bounded retry at 5 mrad / −6 µm before any Z move. **Source not archived (unavailable).** |
| Simulator re-evaluation | s4 +0.0273, s5 −0.0410, **s6 +0.00888 µm**; 3/3, score 0.9782 (6 frames on s6) |
| Acceptance | Re-executed now with `factory.promotion.promote`: **promoted** (clean rate 0.667 → 1.000) |
| Caveats | n = 3; the model chose two integers from a human-defined set; seed-6 start differs slightly between sessions (0.5425 vs 0.5403 µm); controller sources unavailable. |

Nothing here was reconstructed: where the original file is missing, the trace says so.

## 2. C2 kernel generated and repaired by Claude, judged by the oracle (historical Refined factory)

Evidence: `experiments/refined_factory/records/full-01/center_c2_aperture/{1,2,3}/` (request, proposal, usage, failure).

| Attempt | Kind | Tokens in/out | Est. USD | Recorded verdict | Re-judged now: pinned / public oracle |
|---|---|---|---|---|---|
| 1 | generation | 347 / 759 | 0.008284 | oracle: `xs=[5776] … wanted (-9, 9) got (-9, -9)` (Y sign) | reject / reject |
| 2 | repair | 1003 / 572 | 0.007726 | oracle: outlier case gave −0.00036 instead of 0 | reject / reject |
| 3 | repair | 1088 / 293 | 0.005106 | 126 cases pass; composed skill evaluated | **pass / reject** |

The prompts carried human calibration values (target (1600, −1200), gain ±348) and human hints in the repairs
(“Divide target minus measured by NEGATIVE 348 for Y. Use plain median…”). These are **guided** repairs.

**Live re-execution of the loop (2026-12-17; recorded model replies, live twin).** `python -m factory demo --live-twin`:
on the pinned profile c001/c002 are rejected (0 s twin) and c003 runs on the twin: 3/3, score 0.9664, promoted. On
public main all three are rejected by the profile-aware oracle and the loop stops without spending twin time. That
shows the loop detects that a recorded model-written kernel no longer fits the benchmark.

## 3. C2 compatibility repair on the live twin (deterministic; no model call)

Evidence: `experiments/compat_20261217/c2compat_live_run/record.json`. Command: `python -m factory c2-compat --live --cross-profile`.

1. Incumbent V5 C2 (`1539fa41`) on public main: 0/3; diagnosis `BIASED_FIXED_POINT`×3, `POOR_APERTURE_CONVERGENCE`×3.
2. Factory-side calibration (twin truth, development only): centred-aperture walk (−1.2, 0.6) nm/unit → target (0, 0).
3. Deterministic candidate (`e9feabb6`): 3/3, score 0.9783 → **promoted** (`promotion.promote`).
4. Cross-profile: the same candidate on pinned 0/3 → the constant is benchmark-specific.
166 s wall time, 0 model calls. The same command on the pinned profile returns `nothing_to_repair`.

## 4. Recorded model replies through the current factory on public main (2026-12-17)

Evidence: `experiments/tempo_20261217/factory_loop_public/`. Command:
`python3 -m factory demo --live-twin --profile public --task <task>`. No new API call; everything after the reply
is executed now, including the twin run with the official grader.

| Task | Candidate | Status | Reason or result |
|---|---|---|---|
| tem_autofocus | c001 | parse error | empty reply (3 500-token cap in the original call) |
| | c002 | rejected by validation | `FORBIDDEN_SYNTAX: FunctionDef is not allowed` |
| | c003 | rejected by oracle | duplicate offset or frame budget at target -2825 nm |
| | c004 | **evaluated, promoted** | 3/3 clean on seeds 1-3, score 0.9806, 17.8 s twin time |
| eucentric_height | c001 | **evaluated, promoted** | 3/3 clean, score 0.9791, 19.2 s twin time |
| raster_count | c001 | rejected by oracle | filter mismatch |
| | c002 | not evaluated | twin process failed on the 4 GB machine (`SIM_INIT_FAILURE`); not a candidate failure |

Three rejected candidates cost no twin time. The lineage is printed by
`python3 -m factory lineage --run-dir experiments/tempo_20261217/factory_loop_public/<run>`.

## Running new live experiments on your laptop

The key stays in `.env`; it is never printed or logged. Every command has a cost cap and a persistent SQLite ledger.

```bash
# a) Live LLM repair of a REAL current failure: the recorded C2 kernel on public main (cap $0.25)
python3 -m factory repair --task center_c2_aperture \
  --incumbent experiments/refined_factory/records/full-01/merged/center_c2_aperture.py \
  --profile public --llm-diagnosis --max-cost 0.25 --max-iterations 3 --run-dir runs/c2-live-repair
#    blind variant (model sees only the diagnosis, not the calibration):  FACTORY_KNOWLEDGE=0 python3 -m factory repair ...
python3 -m factory lineage --run-dir runs/c2-live-repair

# b) Fresh generation with a scientific proposal call first (cap $0.25)
python3 -m factory generate --task eucentric_height --propose --max-cost 0.25 --run-dir runs/height-live

# c) Controlled ablation pilot A-E (prints the plan; --live spends, default cap $1.00 total)
python3 -m factory ablation --pilot
python3 -m factory ablation --pilot --live
```

Each run writes `memory.json` (every candidate, prompt, reply, tokens, estimated cost, twin seconds, diagnosis,
acceptance), `events.jsonl`, `ledger.sqlite3` and `artifacts/<candidate>/`. Report only what those files contain.
