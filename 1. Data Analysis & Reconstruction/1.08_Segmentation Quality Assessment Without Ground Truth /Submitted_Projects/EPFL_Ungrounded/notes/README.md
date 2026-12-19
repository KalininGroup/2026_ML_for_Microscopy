# Handoff logs

One append-only file per person: `max.md`, `sam.md`. Every Claude session appends 3-5 lines at the end:
date and time, task id, what was done, what is next, gotchas. A new session reads the last entries first.
Never edit the other person's file.
