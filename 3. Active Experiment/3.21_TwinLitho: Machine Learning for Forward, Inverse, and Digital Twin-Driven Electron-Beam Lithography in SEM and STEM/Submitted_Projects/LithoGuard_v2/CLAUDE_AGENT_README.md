# Team experiment: Claude-directed digital twin
The optional agent calls the same bounded calibration and dose-planning routines.
The existing benchmark is unchanged; this is an additional simulation experiment.
The offline mode is **not** a Claude result and must not be submitted as such.

## Windows quick start
Extract the ZIP and open the LithoGuard folder in VS Code or Command Prompt.
Run:
```
python -m pip install -r requirements.txt anthropic
python claude_agent.py --output offline_test.json
python claude_agent.py --live --model YOUR_CONSOLE_MODEL_ID --output claude_run.json
```
Replace YOUR_CONSOLE_MODEL_ID with a model enabled for your Anthropic Console account.
The script prompts for the API key without displaying or saving it. Do not share the key.
The live mode may make up to 8 API calls, with at most 4 fabrication trials and 2 diagnostics.
Use the awarded credits and check your account's spend limit before running.

## Team's own experiment
1. Choose experiment hypotheses, seeds and target families yourselves before seeing results.
2. Run the deterministic baseline and the live Claude agent on the same seed and family.
3. Record whether agent actions improve, match, or worsen the offline control, including dose and token use.
4. Review the logs and independently write an interpretation. The code is AI-assisted; do not claim that an offline result was from Claude or that the team developed work it did not develop.
5. If the organizers confirm eligibility, include only measured results and accurate contribution details.

Use --seed and --family to change the case; submit no API keys, prompts containing private data, or credentials.
The experiment is a synthetic digital twin, not real hardware.
