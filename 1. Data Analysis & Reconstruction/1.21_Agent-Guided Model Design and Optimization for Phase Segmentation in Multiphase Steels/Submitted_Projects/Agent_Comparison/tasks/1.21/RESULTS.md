# 1.21 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

On the 20-field validation proxy, the selected B2 model raised mean overlap from 0.7509 to 0.7927 and reduced phase-fraction error from 4.884 to 3.690 percentage points. Error fell from 5.564 to 4.060 points on seven exposed public fields.

Continued training accounted for most of the overlap gain. The foreground Dice term added 0.0025 mean IoU over the compute-matched continuation. One training field and one validation field share microstructure. The seven public fields had prior aggregate exposure. The earlier proxy-only and execution caps were team choices.

No independent review in this snapshot.

## Sources for this handover

[Baseline](../../tasks/1.21/baseline) · [Research](../../tasks/1.21/research) · [llm-ml notes](../../shared/llm-ml/BASELINE.md)

- [tasks/1.21/RESTART.md](../../tasks/1.21/RESTART.md)
- [shared/llm-ml/BASELINE.md](../../shared/llm-ml/BASELINE.md)
- [tasks/1.21/baseline/t121_b0.py](../../tasks/1.21/baseline/t121_b0.py)
- [tasks/1.21/baseline/t121/1.21_README.md](../../tasks/1.21/baseline/t121/1.21_README.md)
- [tasks/1.21/baseline/t121/zip_listing.json](../../tasks/1.21/baseline/t121/zip_listing.json)
- [archive/swarm/DEFERRED.md](../../archive/swarm/DEFERRED.md)
- [tasks/1.21/baseline/t121/proxy-split.json](../../tasks/1.21/baseline/t121/proxy-split.json)
- [tools/public_inputs.json](../../tools/public_inputs.json)
- [tools/verify_input.py](../../tools/verify_input.py)
- [tasks/1.21/research/zou47-replay.json](../../tasks/1.21/research/zou47-replay.json)
- [tasks/1.21/research/zou47-audit-0158.json](../../tasks/1.21/research/zou47-audit-0158.json)
- [tasks/1.21/research/zou47-audit-0224.json](../../tasks/1.21/research/zou47-audit-0224.json)
- [tasks/1.21/research/zou47-audit-0244.json](../../tasks/1.21/research/zou47-audit-0244.json)
- [tasks/1.21/research/zou47-audit-0304.json](../../tasks/1.21/research/zou47-audit-0304.json)
- [tasks/1.21/research/zou47-audit-0333.json](../../tasks/1.21/research/zou47-audit-0333.json)
- [tasks/1.21/research/zou47-audit-0413.json](../../tasks/1.21/research/zou47-audit-0413.json)
- [tasks/1.21/research/zou47-audit-0517.json](../../tasks/1.21/research/zou47-audit-0517.json)
- [tasks/1.21/research/zou47-audit-0620.json](../../tasks/1.21/research/zou47-audit-0620.json)
- [tasks/1.21/research/public-1217/evidence.json](../../tasks/1.21/research/public-1217/evidence.json)
- [tasks/1.21/research/public-1217/seg.py](../../tasks/1.21/research/public-1217/seg.py)

## Candidate methods, including untested ideas

[m-S6-05 · 45](../../archive/swarm/methods.jsonl#L45) · [m-S2-09 · 82](../../archive/swarm/methods.jsonl#L82) · [m-S2-19 · 92](../../archive/swarm/methods.jsonl#L92) · [m-S2-20 · 93](../../archive/swarm/methods.jsonl#L93) · [m-S2-21 · 94](../../archive/swarm/methods.jsonl#L94) · [m-P9L-21 · 127](../../archive/swarm/methods.jsonl#L127) · [m-P9L-22 · 128](../../archive/swarm/methods.jsonl#L128) · [m-P9L-29 · 135](../../archive/swarm/methods.jsonl#L135) · [m-P9L-30 · 136](../../archive/swarm/methods.jsonl#L136) · [m-P9L-31 · 137](../../archive/swarm/methods.jsonl#L137)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
