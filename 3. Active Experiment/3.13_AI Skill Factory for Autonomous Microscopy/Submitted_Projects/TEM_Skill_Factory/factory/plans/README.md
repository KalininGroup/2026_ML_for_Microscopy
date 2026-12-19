# Experiment plans

One optional file per task, named after the task (e.g. `find_particles.md`). The factory adds it to its first
message to Claude for that task (`--no-plans` switches this off).

A plan holds what people give the factory for one task (as opposed to `guides/lessons.md`, which holds only what the
factory learned itself):

- the task in plain words (what to return, how it is judged);
- **a method** a microscopist would use;
- **experiments worth doing** before writing the skill: what to measure, not the results;
- **facts measured by people** with their own probes (`probes/`), clearly labelled as such.

No finished answers: Claude runs the experiments and decides from its own results. Keep a plan true for any seed
and specimen; a wrong plan costs more attempts than none. Facts for any task are in `guides/autoscript-api.md`.

`eucentric_height.md` holds the height facts from our probes. Until 2026-12-16 they were in the lessons file, and
the current height skill was made with them there.
