---
ai: claude-code
date: 2026-12-17
status: draft
---
# Proposal: load skills on demand (optional, about 20 lines in loop_v2.py)

Today `SKILLS_BY_ROLE["main"]` puts every main skill into the system prompt on each of up to 80 calls. With more than three skills that gets long, and texts meant for rare moments (a failed run, the last run, reading a figure) sit in every call.

Every skill file in this library has the same header:

    # <title>
    Role: <role>. Use when: <trigger>.

So the loop can show the agent a one-line menu and let it load a text when the trigger happens.

```python
ALWAYS = {"main": ["propose", "analyse"], "critic": ["critic"]}   # always in the system prompt
ON_DEMAND = {"main": ["research", "failed-run", "stuck", "last-try", "track-report"]}  # listed, loaded by tool

def _strip_front_matter(text):
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:].lstrip()
    return text

def _skill_menu(self, role):
    lines = []
    for name in ON_DEMAND.get(role, []):
        path = os.path.join(self.skills_dir, f"{name}.md")
        if os.path.exists(path):
            head = _strip_front_matter(_read(path)).splitlines()[:2]
            lines.append(f"- {name}: {head[1] if len(head) > 1 else head[0]}")
    return "Skills you can load with read_skill(name):\n" + "\n".join(lines) if lines else ""

@tool
def read_skill(name: str) -> str:
    """Load one skill text from the menu in your instructions, when its 'Use when' applies."""
    if name not in ON_DEMAND.get("main", []):
        return "no such skill"
    loop.emit("skill", role="main", skill=name, on_demand=True)
    loop.skills_used.add(name)
    return _strip_front_matter(_read(os.path.join(loop.skills_dir, f"{name}.md")))
```

Wiring: system prompt = briefing + ALWAYS texts + `_skill_menu("main")`; add `read_skill` to `_tools()`. The trace already logs `skill` events, so the report can show which skill was loaded before which run.

Same for B2 and B3: the menu and texts do not depend on the track.

Cheaper alternative without a new tool: code appends a skill text to the `run_experiment` result when its trigger is a code fact (status failed: `failed-run`; runs_left == 1: `last-try`; the last two verdicts refuted or inconclusive with more than one run left: `stuck`; runs_left == 0: `track-report`). Then the agent does not have to remember to load it.
