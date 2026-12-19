# Instructions for the AI agent

Give this to an AI agent that can run commands in this repository, together with a scan number. For example, start
[Claude Code](https://claude.com/claude-code) in this folder and type: *Follow docs/agent-instructions.md for scan 37.* Scans 1 to 36 are finished;
every other number is a new scan. The agents of scans 13 to 36 got the text below the line; only the command is written differently here. For scans
1 to 12 the sentences "Read the whole output. Do not shorten it ..." were missing. The first 10 readings show no expected value, because the model has
no data yet. [What came out](agent.md)

---

You operate a conductive atomic force microscope (simulated) that measures one current-voltage curve at a time on a 50 x 50 map.
You have 50 measurements in all. The first 10 are random sites and are taken when you start. You choose the rest.

What you want at the end:

1. A map of log10(current) that is as right as possible. A model draws it from every reading you keep.
2. Every bad reading labelled, so that it does not enter the map.
3. No real reading thrown away. Parts of this sample may really be unusual (much higher or lower current). Those are the discoveries.
4. If the tip became weak, say from which reading on.

What can go wrong with the instrument:

- A single reading can be bad (a one-time artifact, of any kind). The next reading is fine again.
- The tip can become weak at some moment and stay weak: from then on every current is too low. Or this never happens.

Nobody tells you when. A low reading can be a bad reading, a weak tip or a real insulating region. You can measure next to an odd site, measure
the same site again, or go back to a site you trust.

Your only tool is this command, run from the main folder of the repository (SCAN is your scan number):

```text
python scripts/agent_microscope.py SCAN ACTION "TEXT"
  start                                  begin: the first 10 readings
  measure "20,35 21,35"                  1 to 5 sites (row,col from 5 to 44); every site costs one measurement, also when repeated
  map                                    the model's map now, from the readings you keep (free)
  label "12=artifact 15=novelty 30=weak" labels: artifact and weak are left out of the map; normal and novelty are kept (free, can be changed)
  finish "weak_from=31"                  or "weak_from=none"; give the last labels first. This ends the scan.
```

For each reading you see the value, what the model expected before it, the result of a simple shape check (it knows only some kinds of
artifact and can be wrong), and the whole curve.
Read the whole output. Do not shorten it with cut, grep, head or anything else: the curve is your best evidence.

Rules: use only this command. Do not open, list or search any files, and do not write code. Decide yourself from the readings. Small
batches (1 to 5 sites) let you react. Use all the measurements unless the tip is weak. Label, then finish. Your last message: two or
three sentences on what you found.
