# Universal agent for GUI instrument control (challenge 3.12)

ML for Microscopy Hackathon 3 · team: Pablo and Prince

Our agent operates three simulated electron microscopes (one SEM, two TEMs) the way a person does: it looks at the
screen, then uses the mouse and keyboard. It never touches the page's code or the simulator's API, which is the rule
of the challenge.

## How it works

1. **Look**: take a screenshot and read the text and buttons on it (OCR plus image processing with OpenCV).
2. **Act**: open the right panel, then click, drag or type.
3. **Check**: take another screenshot. If nothing changed, try another way.

It finds controls by what their labels mean, not by fixed positions, so it copes with different vendor-like layouts.
It runs locally and uses no paid AI service.

## Set it up

You need **Python 3.12** and **git**. Everything is installed inside this folder (about 1 GB to download).

```
python install.py
python run_test.py --guis sem --show
```

`--show` opens the browser so you can watch. Keep your own mouse pointer out of that window, because it can disturb the
agent. One microscope takes about 7 to 15 minutes, and a short summary is printed at the end. Close other heavy programs
first: with little free memory it is slower and fails more often.
Tested on Windows 11 and on Linux (Rocky 8, no screen, no admin rights): on Linux use a conda environment with Python 3.12,
and run without `--show`. The first full Linux run passed every SEM task; on the TEMs a few beam tasks failed (with the
Linux fonts the OCR read a "+" button as text) and one magnification change on a slow computer. Both are fixed, and the
Linux re-run is pending. Not tested on a Mac. If something breaks, please write down the error.

Useful options:

| Option | Meaning |
|---|---|
| `--guis sem tem200 tem300` | which microscopes to test |
| `--seed 11` | another set of random layouts |
| `--layout zeiss` | a fixed layout, good for practice (the score uses `random`) |
| `--level 2` | harder: floating windows that cover each other |

## Results so far

Full scoring test with two random layouts per microscope, our own agent, Dec 15. Score from 0 to 1, then tasks passed:

| Level | Microscope | seed 2026 | seed 7 | seed 31 |
|---|---|---|---|---|
| 1 | SEM | 0.999 (14/14) | 0.998 (14/14) | 0.999 (14/14) |
| 1 | TEM 200 kV | 0.998 (16/16) | 0.998 (16/16) | 0.993 (16/16) |
| 1 | TEM 300 kV | 0.998 (16/16) | 0.998 (16/16) | 0.998 (16/16) |
| 2 | SEM | 0.998 (14/14) | 0.993 (14/14) | 0.996 (14/14) |
| 2 | TEM 200 kV | 1.000 (16/16) | 1.000 (16/16) | 0.999 (16/16) |
| 2 | TEM 300 kV | 0.999 (16/16) | 0.999 (16/16) | 0.999 (16/16) |

- Level 1 has docked panels. Level 2 has floating windows that cover each other.
- "Tasks passed" does not count `parse_gui` (listing every control on the screen), which gives partial credit and is part
  of the score.
- Seed 31 was new for the agent: every task passed the first time. Afterwards we used one of its screens to improve the
  control list. For the other two seeds we looked at the failures and fixed them.
- A few TEM runs are from just before that last change to the control list, which does not affect the tasks.
- These are only three seeds, so please do not read them as a final score.

## Where things are

| File | What it does |
|---|---|
| `agente/my_agent.py` | the functions that the test calls, and the SEM steps |
| `agente/tem.py` | the TEM steps |
| `agente/hands.py` | finding panels, clicking, typing, checking |
| `agente/eyes.py` | reading the screen: text, buttons, image sharpness |
| `agente/rects.py` | listing every control on the screen (`parse_gui`) |
| `agente/banco.py` | starts the official test with its own simulators and prints the summary |
| `agente/lote.sh`, `agente/tabla.py` | run several tests in a row, and make the table above |
| `agente/video.py` | turns saved steps (`GUI_AGENT_TRACE=<folder>`) into a short video |
| `agente/t_linuxbench.py` | the official test with the fonts of a Linux server (DejaVu), to see Linux problems on Windows |
| `agente/t_*.py` | small tests of single parts (comments in Spanish) |
| `para_prince/english/` | before/after screenshots |

## How to report a failure

Open an issue, or send a message, with: the exact command, the microscope, and the line of the output where `"ok"` is
`false` (it includes the task and the `layout_seed`, so we can replay exactly the same screen). Please attach the step
log too: every run writes what the agent read and pressed to `agente/gui_agent_runs/notes_<date>_<time>.txt`.
