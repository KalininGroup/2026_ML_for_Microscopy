# One Agent, Any Microscope

**Riya Bisht, team CogworksRSI**

An agent that operates electron microscope software from the screen alone: screenshots in, mouse and keyboard out.
It does not read the page behind the screen and does not call an instrument API.

Entry for challenge 3.12 (Universal Agent for GUI Instrument Control) of the Machine Learning for Microscopy
Hackathon 3, December 2026. [Write-up (2 pages)](writeup/writeup.pdf)

## How it works
1. **Look.** Take a screenshot, read its text (RapidOCR) and find the outline of each control (OpenCV edges). `agent/eyes.py`
2. **Understand.** Match each control to its job, across five makers' names and layouts. `agent/agent.py`
3. **Act.** Click, type or scroll.
4. **Check.** Read the value again. The agent learns which button goes up and how far one press goes.

The SEM focus is set as an operator does it: zoom in, step the working distance, keep the sharpest image.

## Run it
The bench and the simulators come from the organizers and are not copied here.

    git clone https://github.com/christophys/MLM3_Challenges
    git clone https://github.com/ben-mengz/EDMORE
    python3.12 -m venv .venv
    .venv/bin/pip install -r requirements.txt -r MLM3_Challenges/requirements.txt
    .venv/bin/pip install EDMORE/vendor/talos-twin/wheels/*.whl
    .venv/bin/playwright install chromium
    agent/start_twins.sh            # leave running, in its own terminal
    agent/bench.sh my_run           # level 1; add --level 2 for floating panels

Tested with MLM3_Challenges at a0e4aeb and EDMORE at 82263a1, on macOS with Python 3.12.

## What is development-only
Files named `agent/dev_*.py` use the bench's own answers to measure the agent on practice screens. The agent never
imports them. The makers' button names in `agent/agent.py` were collected by reading the simulators' interface files.

## Results
Every bench result is in `results/`. These are our own runs of the practice bench, not the judges' scores.

## Credits
Simulators: EDMORE (Apache-2.0). Bench and challenge: christophys/MLM3_Challenges (Apache-2.0). Text recognition:
RapidOCR with PaddleOCR models. Written with help from Claude.

## Licence
Our code is released under the Apache License 2.0, see `LICENSE`. The simulators, the bench and the libraries keep their own licences.
