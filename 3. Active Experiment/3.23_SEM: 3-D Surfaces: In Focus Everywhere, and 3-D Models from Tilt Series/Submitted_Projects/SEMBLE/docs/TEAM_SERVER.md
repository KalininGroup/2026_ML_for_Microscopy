# Team server

We have a shared Linode VM for challenge 3.23: two GeminiSEM twins, one MCP server per twin, and JupyterLab,
all behind nginx with TLS and basic-auth. Boris set it up on 15 Dec 2026.

No credential, IP or hostname is in this file or anywhere else in the repo. Ask in the team Slack channel for the
address and the password. If you were not given them, post `NEED` there.

## What it is for

- Run your own experiments on real instrument time without competing for your laptop's CPU.
- Two independent twins: each is one microscope (one stage, one focus). Agree in Slack who uses which twin before
  you start, so you do not move each other's stage.
- JupyterLab on the same machine, so a script talking to a twin has no network hop.
- An MCP endpoint per twin, so an AI agent (Claude Code or similar) can drive a twin directly, the same way a
  script does through `open_session`.

## How to connect

1. Open the JupyterLab address in a browser, log in with the shared user and password.
2. In a notebook or terminal there:

   ```python
   from mlm3.sem import open_session, grab, last_truth
   s = open_session("S2-a", seed=3, port=8300)              # twin 1
   s = open_session("S2-a", seed=3, port=8400)               # twin 2
   s = open_session("S3-c", seed=3, prefer="harness")        # option B, no twin needed, your own process
   ```

3. To watch a twin while you work, open its page address in another tab (same user and password).
4. To point an AI agent at a twin instead of a script, add its MCP address as an HTTP MCP server with the
   same basic-auth credentials in the `Authorization` header. Ask in Slack for the exact command if you need it.

## The web app

The team web app runs at `https://webapp.<domain>` (ask in Slack for the address). It uses the same login. Upload a
frame set or run an example. Until the real reconstruction code exists, results are labelled mock. The bench
(`bench/`, `solvers/`) starts solvers on the harness there, not on the shared twins, so it does not move anyone's stage.
Details: `infra/sem-server/README.md`, section "Web app".

## Rules

- Do not use `ground_truth` / `last_truth` / the twin's `/truth` endpoint inside code that is meant to be scored.
  It is there for learning the twin and checking your own pipeline on practice seeds, not for the submission.
- Practice seeds (below 1000) only on the shared server for now. Secret seeds are not used here.
- Do not install anything system-wide without posting in Slack first; the server is shared.
- If a twin looks stuck or wrong (wrong seed, left in a strange state), post in Slack before restarting it:
  someone else's run may be using it.
- The server is deleted after the event (or sooner, once we stop needing it). Save anything you care about to the
  shared Drive folder or to your own frame sets in git (see `INTERFACES.md`), not only on the server.

## How it was set up

`infra/sem-server/setup.sh` is the exact script that configured it, and `infra/sem-server/README.md` explains how
to run it again, on this VM or a new one. It installs EDMORE and MLM3_Challenges, starts one twin and one MCP
server per twin under systemd, puts JupyterLab behind the same login, and gets a Let's Encrypt certificate through
sslip.io so no domain purchase is needed.

## Known issues

- Not yet tried from inside the AI tools most of us use day to day (Claude Code, ChatGPT, Gemini) against the MCP
  address; only tested with direct HTTP calls. If you try it, post `DONE` or `BLOCKED` in Slack.
- A big S3 frame (2048 x 1536) takes about two minutes and close to 2 GB of memory. If two or three people render
  large frames at once, things slow down; coordinate in Slack if that happens.
